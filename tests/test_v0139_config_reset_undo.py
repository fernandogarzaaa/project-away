"""v0.1.39: ``away config init`` (reset to defaults) keeps the settings it replaces in
``config.yaml.before-reset`` and says how to get them back; ``away config restore`` brings them back.
Before, the only copy was config.yaml.bak, which the next settings change replaced."""

from __future__ import annotations

from pathlib import Path

import pytest

from away import cli
from away import config as C
from away.app import uninstall


@pytest.fixture
def cfgfile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    p = tmp_path / "cfg" / "config.yaml"
    monkeypatch.setenv("AWAY_CONFIG", str(p))
    return p


def test_reset_keeps_a_copy_and_restore_brings_it_back(cfgfile: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["voice", "sensitivity", "0.9"]) == 0
    capsys.readouterr()
    assert cli.main(["config", "init"]) == 0
    out = capsys.readouterr().out
    kept = cfgfile.with_name("config.yaml.before-reset")
    assert f"Your previous settings are kept in {kept}" in out and "away config restore" in out
    assert C.load(cfgfile)[0].voice.vad_sensitivity == 0.5
    assert C.load(kept)[0].voice.vad_sensitivity == pytest.approx(0.9)
    # a later change replaces config.yaml.bak but not the before-reset copy
    assert cli.main(["voice", "mode", "toggle"]) == 0
    assert cli.main(["voice", "mode", "push_to_talk"]) == 0
    capsys.readouterr()
    assert cli.main(["config", "restore"]) == 0
    assert "brought back your settings" in capsys.readouterr().out
    assert C.load(cfgfile)[0].voice.vad_sensitivity == pytest.approx(0.9)


def test_restore_without_a_reset_says_so(cfgfile: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["config", "restore"]) == 2
    assert "no earlier settings to bring back" in capsys.readouterr().err


def test_a_damaged_copy_changes_nothing(cfgfile: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["voice", "sensitivity", "0.8"]) == 0
    cfgfile.with_name("config.yaml.before-reset").write_text("voice: [unclosed\n", encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["config", "restore"]) == 2
    assert "cannot be used" in capsys.readouterr().err
    assert C.load(cfgfile)[0].voice.vad_sensitivity == pytest.approx(0.8)


def test_first_init_has_nothing_to_keep(cfgfile: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["config", "init"]) == 0
    assert "previous settings" not in capsys.readouterr().out
    assert not cfgfile.with_name("config.yaml.before-reset").exists()


def test_uninstall_keep_config_keeps_the_copy() -> None:
    assert any(p.name == "config.yaml.before-reset" for p in uninstall.config_files())
