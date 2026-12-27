# Changelog

## 2026-12-27

### Fixed
- **SSRF guard.** Page fetching is documented as blocking IPv4 addresses embedded in IPv6, but accepted the NAT64 (`64:ff9b::/96`) and IPv4-compatible
  (`::/96`) forms of internal addresses. On a network with a NAT64 gateway, `64:ff9b::a9fe:a9fe` reaches the cloud metadata service. Both are now
  checked by the address they carry.

### Added
- `python -m research_analyst.evaluation.verify_results` rebuilds the README's tables from the saved scores and verdicts, and recomputes the metrics that
  need no model from the 90 saved reports. It needs no key or network, and runs in CI and in the test suite.
- MIT license.

### Changed
- The README is a third of its former length and leads with the results. Nothing was dropped: the full comparison, definitions and history are in
  `docs/EVALUATION.md`, the reasoning behind the design in `docs/ARCHITECTURE.md`, and reliability, configuration and queue mode in `docs/OPERATIONS.md`.
- CI runs once per pull request instead of twice, with read-only permissions.
