import pytest

from agent_loop.config import DEFAULT_MODEL, ConfigError, Settings


def test_requires_api_key() -> None:
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        Settings.from_env(load_dotenv_file=False)


def test_reads_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "  key  ")
    settings = Settings.from_env(load_dotenv_file=False)
    assert settings == Settings(groq_api_key="key", model=DEFAULT_MODEL, max_steps=8)


def test_reads_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "key")
    monkeypatch.setenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    monkeypatch.setenv("AGENT_MAX_STEPS", "3")
    settings = Settings.from_env(load_dotenv_file=False)
    assert settings.model == "llama-3.3-70b-versatile"
    assert settings.max_steps == 3


@pytest.mark.parametrize("value", ["abc", "0"])
def test_rejects_bad_max_steps(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "key")
    monkeypatch.setenv("AGENT_MAX_STEPS", value)
    with pytest.raises(ConfigError, match="AGENT_MAX_STEPS"):
        Settings.from_env(load_dotenv_file=False)
