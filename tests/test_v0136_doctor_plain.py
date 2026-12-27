"""v0.1.36: `away doctor` speaks plain words in a terminal, with one fix per missing piece; JSON stays for scripts."""

from __future__ import annotations

import json
from typing import Any

import pytest

from away import cli


def _info(**over: Any) -> dict[str, Any]:
    info: dict[str, Any] = {
        "version": "9.9.9",
        "config": "/c/config.yaml",
        "data_dir": "/d",
        "extras": {k: {m: True for m in mods} for k, mods in cli.EXTRAS.items()},
        "models": {"hand_landmarker.task": True, "face_landmarker.task": True},
        "unknown_config_keys": [],
    }
    info.update(over)
    return info


def test_all_good_says_so_in_plain_words() -> None:
    out = "\n".join(cli.doctor_lines(_info()))
    assert "Project Away 9.9.9 check-up" in out
    assert "Everything looks good." in out
    assert "MISSING" not in out
    assert "/c/config.yaml" in out and "away doctor --json" in out


def test_missing_voice_names_the_pip_fix_once() -> None:
    info = _info()
    info["extras"]["voice"] = {"faster_whisper": False, "sounddevice": True}
    lines = cli.doctor_lines(info)
    bad = [ln for ln in lines if "MISSING" in ln]
    assert bad == ['  MISSING  Voice typing and voice commands. Fix: pip install "project-away[voice]"']
    assert lines[-4] == "1 thing(s) to fix (see Fix: above)."


def test_hands_and_runtime_models_are_one_line() -> None:
    info = _info()
    info["extras"]["hands/face"] = {"mediapipe": False, "cv2": False}
    info["extras"]["runtime models"] = {"onnxruntime": False}
    bad = [ln for ln in cli.doctor_lines(info) if "MISSING" in ln]
    assert len(bad) == 1 and "project-away[hands]" in bad[0]


def test_installed_app_says_reinstall_and_frozen_setup() -> None:
    info = _info(models={"hand_landmarker.task": False, "face_landmarker.task": True})
    info["extras"]["control"] = {"pynput": False, "pyperclip": True}
    out = "\n".join(cli.doctor_lines(info, frozen=True))
    assert "pip install" not in out
    assert "reinstall Project Away from the download page" in out
    assert "Hand tracking model (not downloaded yet). Fix: ProjectAway setup" in out


def test_optional_extras_are_not_problems() -> None:
    info = _info()
    info["extras"]["train"] = {"torch": False, "onnx": False}
    info["extras"]["parakeet (optional, not in installers)"] = {"nemo": False}
    assert "Everything looks good." in cli.doctor_lines(info)


def test_unknown_settings_are_a_note_not_a_problem() -> None:
    keys = [f"k{i}" for i in range(7)]
    out = cli.doctor_lines(_info(unknown_config_keys=keys))
    note = next(ln for ln in out if "NOTE" in ln)
    assert "7 setting(s)" in note and "k4 ..." in note and "k5" not in note
    assert "Everything looks good." in out


def test_cli_picks_json_when_piped_and_plain_on_request(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["doctor"]) == 0  # capsys is not a terminal: JSON, as before
    assert "extras" in json.loads(capsys.readouterr().out)
    assert cli.main(["doctor", "--plain"]) == 0
    assert "check-up" in capsys.readouterr().out
    assert cli.main(["doctor", "--json"]) == 0
    json.loads(capsys.readouterr().out)


def test_terminal_gets_plain_words(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    assert cli.main(["doctor"]) == 0
    assert "check-up" in capsys.readouterr().out
