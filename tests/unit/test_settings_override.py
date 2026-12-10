"""override_settings: context-scoped settings, so callers (e.g. the evaluation harness) never mutate the global object."""
import asyncio
import threading

import pytest

from research_analyst.config import Settings, current_settings, override_settings, settings


def test_override_is_scoped_and_global_is_untouched():
    base = current_settings()
    before = settings.debate_max_rounds
    with override_settings(debate_max_rounds=before + 5) as scoped:
        assert settings.debate_max_rounds == before + 5 and current_settings() is scoped and scoped is not base
        assert settings.fetch_pages == base.fetch_pages                 # everything else is inherited
    assert settings.debate_max_rounds == before and current_settings() is base and base.debate_max_rounds == before


def test_overrides_nest_and_are_validated():
    with override_settings(debate_max_rounds=1):
        with override_settings(fetch_pages=False):
            assert settings.debate_max_rounds == 1 and settings.fetch_pages is False
        assert settings.fetch_pages is current_settings().fetch_pages
    with override_settings(debate_max_rounds="2"):                       # type: ignore[arg-type]
        assert settings.debate_max_rounds == 2
    with pytest.raises(ValueError, match="no_such_setting"), override_settings(no_such_setting=1):
        pass


def test_override_reaches_tasks_and_threads_but_not_other_contexts():
    seen: dict[str, int] = {}

    async def probe(name: str) -> None:
        await asyncio.sleep(0)
        seen[name] = settings.search_max_results

    async def run(name: str, n: int) -> None:
        with override_settings(search_max_results=n):
            await asyncio.gather(probe(name), asyncio.to_thread(lambda: seen.__setitem__(name + "-thread", settings.search_max_results)))

    async def main() -> None:
        await asyncio.gather(run("a", 11), run("b", 22), probe("outside"))

    asyncio.run(main())
    assert seen == {"a": 11, "a-thread": 11, "b": 22, "b-thread": 22, "outside": current_settings().search_max_results}


def test_a_plain_thread_sees_the_global_settings():
    out = []
    with override_settings(search_max_results=99):
        t = threading.Thread(target=lambda: out.append(settings.search_max_results))   # new thread = fresh context
        t.start()
        t.join()
    assert out == [current_settings().search_max_results]


def test_writes_inside_an_override_stay_inside(monkeypatch):
    before = current_settings().react_max_steps
    with override_settings():
        settings.react_max_steps = before + 1
        assert settings.react_max_steps == before + 1
    assert settings.react_max_steps == before
    monkeypatch.setattr(settings, "react_max_steps", before + 2)        # outside: the global, as tests expect
    assert current_settings().react_max_steps == before + 2


def test_proxy_exposes_properties_and_typing_class():
    assert isinstance(current_settings(), Settings)
    assert settings.strong_agents == current_settings().strong_agents and "settings proxy" in repr(settings)
