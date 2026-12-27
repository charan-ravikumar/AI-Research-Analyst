"""
tools/fetch.py — bounded, SSRF-guarded page fetching + main-text extraction.

Search snippets are 1-2 sentences; this lets the Reader work from real page
text.  Design constraints (all enforced here, all tested offline):

  * http/https only; every hop (incl. redirects, max 3) is validated
  * host must resolve ONLY to globally routable IPs (``ipaddress.is_global``, an allow-list: blocks loopback,
    RFC1918, link-local / metadata, CGNAT and every other special-purpose range, including IPv4 addresses embedded
    in IPv6, NAT64 included) — search results are untrusted input
  * hard timeout, hard byte cap (streamed), HTML content types only
  * bounded concurrency
  * never raises: failures return None and the caller keeps the snippet

Known limit: validation resolves DNS separately from the connect, so a DNS
rebinding attacker could still race it; pinning the resolved IP would need a
custom transport.  Acceptable for a research tool without credentials in scope.
"""
from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Awaitable, Callable, Iterable
from urllib.parse import urljoin, urlparse

import httpx

from research_analyst.config import settings
from research_analyst.observability.logger import get_logger

_log = get_logger("fetch")

_MAX_REDIRECTS = 3
_HTML_TYPES = ("text/html", "application/xhtml+xml")
_HEADERS = {"User-Agent": "ResearchAnalystBot/0.1 (+research tool)", "Accept": "text/html,application/xhtml+xml"}

Resolver = Callable[[str], Awaitable[list[str]]]


async def _default_resolver(host: str) -> list[str]:
    infos = await asyncio.to_thread(socket.getaddrinfo, host, None, proto=socket.IPPROTO_TCP)
    return sorted({str(i[4][0]) for i in infos})


# IPv6 prefixes that carry an IPv4 address in their last 32 bits but have no attribute in ``ipaddress``.  Python calls
# addresses in both of them global, whatever IPv4 address is inside.
_NAT64 = ipaddress.IPv6Network("64:ff9b::/96")              # RFC 6052: a NAT64 gateway forwards to the IPv4 address
_IPV4_COMPATIBLE = ipaddress.IPv6Network("::/96")           # RFC 4291, deprecated: ::a.b.c.d


def _embedded_ipv4(a: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    """The IPv4 address an IPv6 address carries (IPv4-mapped ::ffff:a.b.c.d, NAT64 64:ff9b::/96, IPv4-compatible ::/96,
    6to4 2002::/16, Teredo), if any."""
    if a in _NAT64 or a in _IPV4_COMPATIBLE:
        return ipaddress.IPv4Address(int(a) & 0xFFFFFFFF)
    if a.ipv4_mapped is not None:
        return a.ipv4_mapped
    if a.sixtofour is not None:
        return a.sixtofour
    return a.teredo[1] if a.teredo is not None else None


def _is_public(ip: str) -> bool:
    """True only for a globally routable unicast address (an allow-list: ``is_global``).

    A deny-list of ranges misses some (CGNAT 100.64.0.0/10, 192.0.0.0/24, benchmarking, IPv4-mapped IPv6 forms of
    127.0.0.1 / 169.254.169.254, ...); ``is_global`` is False for every special-purpose range in the IANA registries.
    An IPv6 address that embeds an IPv4 address must pass for both."""
    try:
        a = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return False
    if a.is_multicast or not a.is_global:
        return False
    inner = _embedded_ipv4(a) if isinstance(a, ipaddress.IPv6Address) else None
    return inner is None or (inner.is_global and not inner.is_multicast)


async def is_safe_url(url: str, resolver: Resolver | None = None) -> bool:
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    try:
        ips = await (resolver or _default_resolver)(p.hostname)
    except Exception:  # noqa: BLE001 — unresolvable == unsafe
        return False
    return bool(ips) and all(_is_public(ip) for ip in ips)


def extract_main_text(html: str) -> str | None:
    import trafilatura  # noqa: PLC0415 — heavy import, only needed when fetching
    text = trafilatura.extract(html, include_comments=False, include_tables=False, favor_precision=True)
    return text.strip() if text and text.strip() else None


async def fetch_text(
    url: str,
    *,
    client: httpx.AsyncClient | None = None,
    resolver: Resolver | None = None,
) -> str | None:
    """Fetch ``url`` and return its main text, or None on any failure/refusal."""
    own = client is None
    client = client or httpx.AsyncClient(timeout=settings.fetch_timeout_seconds, headers=_HEADERS, follow_redirects=False)
    try:
        current = url
        for _hop in range(_MAX_REDIRECTS + 1):
            if not await is_safe_url(current, resolver):
                _log.warning(f"refused unsafe/unresolvable url: {current}", step="fetch_refused")
                return None
            async with client.stream("GET", current) as resp:
                if resp.is_redirect:
                    loc = resp.headers.get("location")
                    if not loc:
                        return None
                    current = urljoin(current, loc)
                    continue
                if resp.status_code != 200:
                    return None
                ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                if ctype not in _HTML_TYPES:
                    return None
                buf = bytearray()
                async for chunk in resp.aiter_bytes():
                    buf += chunk
                    if len(buf) > settings.fetch_max_bytes:
                        break                                   # truncate; extract from what we have
                html = bytes(buf[: settings.fetch_max_bytes]).decode(resp.encoding or "utf-8", errors="replace")
            return await asyncio.to_thread(extract_main_text, html)
        return None                                              # too many redirects
    except Exception as exc:  # noqa: BLE001 — network failure must never fail a branch
        _log.warning(f"fetch failed: {url}: {type(exc).__name__}: {exc}", step="fetch_failed")
        return None
    finally:
        if own:
            await client.aclose()


async def fetch_many(
    urls: Iterable[str],
    *,
    client: httpx.AsyncClient | None = None,
    resolver: Resolver | None = None,
) -> dict[str, str]:
    """Fetch several URLs with bounded concurrency; returns {url: text} for successes only."""
    urls = list(dict.fromkeys(urls))
    sem = asyncio.Semaphore(settings.fetch_max_concurrency)
    own = client is None
    client = client or httpx.AsyncClient(timeout=settings.fetch_timeout_seconds, headers=_HEADERS, follow_redirects=False)

    async def one(u: str) -> tuple[str, str | None]:
        async with sem:
            return u, await fetch_text(u, client=client, resolver=resolver)

    try:
        pairs = await asyncio.gather(*(one(u) for u in urls))
    finally:
        if own:
            await client.aclose()
    return {u: t for u, t in pairs if t}
