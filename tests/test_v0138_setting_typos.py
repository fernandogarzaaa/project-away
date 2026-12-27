"""v0.1.38: a misspelt setting in the settings file is ignored (as before), but now Project Away says which
setting it probably meant, so a non-technical user can fix the typo."""

from __future__ import annotations

from pathlib import Path

import pytest

from away import cli
from away import config as cfgmod


@pytest.mark.parametrize(
    ("typo", "meant"),
    [
        ("hand", "hands"),
        ("hands.cursr", "hands.cursor"),
        ("voice.asr_modle", "voice.asr_model"),
        ("voice.Enabled", "voice.enabled"),
        ("hands.cameras[0].devce", "hands.cameras[0].device"),
    ],
)
def test_close_spellings_get_a_suggestion(typo: str, meant: str) -> None:
    assert cfgmod.suggest_setting(typo) == meant
    assert cfgmod.describe_unknown(typo) == f"{typo} (did you mean {meant}?)"


@pytest.mark.parametrize("key", ["totally_new", "voice.zzzzzz", "bindings.foo", "nothere.child", "a note. with dots"])
def test_no_wild_guesses(key: str) -> None:
    assert cfgmod.suggest_setting(key) is None
    assert cfgmod.describe_unknown(key) == key


def test_the_suggestion_is_a_real_setting() -> None:
    cfg, unknown = cfgmod.from_dict({cfgmod.suggest_setting("hand") or "": {}})
    assert unknown == []
    _, unknown = cfgmod.from_dict({"voice": {"asr_modle": "small"}})
    assert unknown == ["voice.asr_modle"]
    _, unknown = cfgmod.from_dict({"voice": {(cfgmod.suggest_setting("voice.asr_modle") or "").split(".")[1]: "small"}})
    assert unknown == []


def test_doctor_note_carries_the_suggestion() -> None:
    info = {
        "version": "9",
        "extras": {},
        "models": {},
        "unknown_config_keys": ["hands.cursr"],
    }
    note = next(ln for ln in cli.doctor_lines(info) if "NOTE" in ln)
    assert "hands.cursr (did you mean hands.cursor?)" in note


def test_config_show_and_warnings_carry_the_suggestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("voice:\n  asr_modle: small\n", encoding="utf-8")
    monkeypatch.setenv("AWAY_CONFIG", str(cfg_file))
    assert cli.main(["config", "show"]) == 0
    assert "# unknown key ignored: voice.asr_modle (did you mean voice.asr_model?)" in capsys.readouterr().out
