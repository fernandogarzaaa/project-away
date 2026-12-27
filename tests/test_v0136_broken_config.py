"""v0.1.36: a settings file with a typo (and no usable backup) no longer stops the app from starting.

Before: config.load() raised, so the tray app, Settings and `away doctor` all crashed with a YAML traceback.
Now the app starts on defaults, keeps a copy as config.yaml.broken and says so in plain words.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from away import config as C


def _broken(tmp_path: Path) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text("hands:\n  camera_index: 1\n  cursor: [\n", encoding="utf-8")
    return p


def test_load_still_raises_for_callers_that_want_to_know(tmp_path: Path) -> None:
    with pytest.raises(yaml.YAMLError):
        C.load(_broken(tmp_path))


def test_load_or_defaults_starts_on_defaults_and_keeps_a_copy(tmp_path: Path) -> None:
    p = _broken(tmp_path)
    original = p.read_text(encoding="utf-8")
    cfg, notes, problem = C.load_or_defaults(p)
    assert C.to_dict(cfg) == C.to_dict(C.from_dict(None)[0])
    assert notes == []
    assert "mistake (near line" in problem and "default settings" in problem
    assert "config.yaml.broken" in problem
    assert (tmp_path / "config.yaml.broken").read_text(encoding="utf-8") == original
    assert p.read_text(encoding="utf-8") == original  # the user's file is not touched


def test_load_or_defaults_uses_the_backup_first(tmp_path: Path) -> None:
    p = tmp_path / "config.yaml"
    C.save(C.from_dict({"hands": {"camera_index": 3}})[0], p)
    C.save(C.from_dict({"hands": {"camera_index": 4}})[0], p)  # backup holds 3
    p.write_text("hands: [1, 2\n", encoding="utf-8")
    cfg, notes, problem = C.load_or_defaults(p)
    assert cfg.hands.camera_index == 3 and problem == ""
    assert any("backup" in n for n in notes)


def test_good_file_has_no_problem(tmp_path: Path) -> None:
    p = tmp_path / "config.yaml"
    C.save(C.from_dict({"hands": {"camera_index": 2}})[0], p)
    cfg, _notes, problem = C.load_or_defaults(p)
    assert cfg.hands.camera_index == 2 and problem == ""


def test_top_level_list_is_a_mistake_too(tmp_path: Path) -> None:
    p = tmp_path / "config.yaml"
    p.write_text("[1, 2]\n", encoding="utf-8")
    _cfg, _notes, problem = C.load_or_defaults(p)
    assert problem.startswith("Your settings file has a mistake, so")


def test_tray_starts_on_defaults_and_remembers_the_note(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from away.app import tray

    p = _broken(tmp_path)
    monkeypatch.setenv("AWAY_CONFIG", str(p))
    monkeypatch.setattr(tray, "config_problem", "")
    cfg, had_config = tray.load_tray_config()
    assert had_config is True
    assert cfg.hands.camera_index == C.from_dict(None)[0].hands.camera_index
    assert "default settings" in tray.config_problem


def test_settings_window_model_opens_on_defaults(tmp_path: Path) -> None:
    from away.app.settings_gui import SettingsModel

    m = SettingsModel(path=_broken(tmp_path))
    assert "default settings" in m.load_problem
    assert not m.dirty


def test_doctor_json_reports_the_problem(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys) -> None:
    import json

    from away import cli

    monkeypatch.setenv("AWAY_CONFIG", str(_broken(tmp_path)))
    assert cli.main(["doctor"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert "default settings" in info["config_problem"]


def test_doctor_plain_words_names_the_fix() -> None:
    from away import cli

    info = {"version": "1", "extras": {}, "models": {}, "config_problem": "Your settings file has a mistake."}
    out = cli.doctor_lines(info)
    line = next(ln for ln in out if "PROBLEM" in ln)
    assert "Your settings file has a mistake." in line and "Fix:" in line
    assert "1 thing(s) to fix (see Fix: above)." in out
