"""Milestone 0 gate: the frozen config schema loads and validates."""

import pytest

from abliteratedllmbot.config import Settings, load_config


def test_example_config_loads():
    cfg = load_config("config.example.yaml")
    assert cfg.ollama.model == "qwen3.6-abliterated:35b-a3b"
    assert cfg.telegram.allowed_user_ids == [106129214]
    assert cfg.formatting.finalize_mode == "rich"
    assert cfg.reasoning.think_mode == "auto"
    assert "<|im_start|>" in cfg.ollama.stop
    # The token is a secret and must NOT come from yaml.
    assert cfg.telegram_bot_token == "" or isinstance(cfg.telegram_bot_token, str)


def test_defaults_hold_without_yaml(tmp_path):
    cfg = load_config(str(tmp_path / "missing.yaml"))  # no file -> pure defaults
    assert cfg.ollama.host == "http://localhost:11434"
    assert cfg.streaming.rollover_chars == 3900


def test_rollover_must_stay_under_telegram_limit():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(streaming={"rollover_chars": 5000})


def test_models_per_page_must_be_a_usable_page_size():
    from pydantic import ValidationError

    assert Settings(commands={"models_per_page": 5}).commands.models_per_page == 5
    for bad in (0, -1, 21):  # a page of zero renders no buttons; 21 is a wall of text
        with pytest.raises(ValidationError):
            Settings(commands={"models_per_page": bad})


def test_groups_defaults_and_blank_prefix_is_rejected():
    from pydantic import ValidationError

    cfg = Settings()
    assert cfg.groups.enabled is True and cfg.groups.prefix == "/."
    assert Settings(groups={"prefix": "  !ai "}).groups.prefix == "!ai"  # trimmed
    with pytest.raises(ValidationError):
        Settings(groups={"prefix": "   "})  # would make every group message a request
    assert cfg.groups.context_messages == 50
    assert Settings(groups={"context_messages": 0}).groups.context_messages == 0  # reading off
    with pytest.raises(ValidationError):
        Settings(groups={"context_messages": -1})


def test_example_config_documents_groups():
    cfg = load_config("config.example.yaml")
    assert cfg.groups.enabled is True and cfg.groups.prefix == "/."
    assert cfg.groups.context_messages == 50
