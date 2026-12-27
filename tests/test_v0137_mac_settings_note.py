"""v0.1.37: the native Mac Settings window says when the settings file could not be read.

v0.1.36 made a settings file with a typo open on the defaults (and keep config.yaml.broken) instead of crashing.
The Tk window showed that sentence in its status line, but the native Mac window had nowhere to show it, so a
person saw their settings silently reset. The bridge document now carries ``load_problem`` and the SwiftUI
window shows it in a banner at the top.
"""

from __future__ import annotations

from pathlib import Path

from away import config as cfgmod
from away.app import settings_bridge as sb

SWIFT = Path(__file__).resolve().parents[1] / "macos" / "SettingsApp" / "Sources" / "ProjectAwaySettings"


def _break_config() -> Path:
    p = cfgmod.config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("hands:\n  camera_index: 1\n  cursor: [\n", encoding="utf-8")
    return p


def test_document_has_no_problem_for_a_good_file() -> None:
    doc = sb.handle({"id": 1, "op": "get"})["document"]
    assert doc["load_problem"] == ""


def test_document_carries_the_plain_words_note_for_a_broken_file() -> None:
    _break_config()
    out = sb.handle({"id": 1, "op": "get"})
    assert out["ok"]
    note = out["document"]["load_problem"]
    assert "mistake" in note and "default settings" in note and "config.yaml.broken" in note


def test_saving_from_the_window_writes_a_good_file_and_drops_the_note() -> None:
    p = _break_config()
    out = sb.set_values({"voice.mode": "toggle"})
    assert out["ok"], out["errors"]
    assert out["document"]["load_problem"] == ""
    cfg, _ = cfgmod.load(p)  # reads fine again
    assert cfg.voice.mode == "toggle"
    assert sb.handle({"id": 2, "op": "get"})["document"]["load_problem"] == ""
    assert p.with_name(p.name + ".broken").exists()  # the broken copy is still kept


def test_a_rejected_change_keeps_the_note() -> None:
    _break_config()
    out = sb.set_values({"hands.cursor.gain": 999})
    assert not out["ok"]
    assert "default settings" in out["document"]["load_problem"]


def test_swift_window_decodes_and_shows_the_note() -> None:
    bridge = (SWIFT / "Bridge.swift").read_text(encoding="utf-8")
    app = (SWIFT / "App.swift").read_text(encoding="utf-8")
    # optional, so a window paired with an older bridge (no key) still decodes the document
    assert "let load_problem: String?" in bridge
    assert "store.document?.load_problem" in app and "ProblemBanner(text: problem)" in app
    assert "struct ProblemBanner: View" in app
