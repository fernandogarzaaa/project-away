"""v0.1.38: `away doctor` says when the speech model is still to download, and when the drive is too full for the
downloads (about 1.6 GB on a typical install), instead of setup failing part way with a disk error."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from away import cli
from away import config as cfgmod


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


def test_missing_speech_model_names_setup() -> None:
    info = _info(models_to_download=["whisper-small"], download_mb=485, disk_free_mb=50_000)
    bad = [ln for ln in cli.doctor_lines(info) if "MISSING" in ln]
    assert bad == ["  MISSING  Speech model for voice typing (not downloaded yet). Fix: away setup"]
    frozen = "\n".join(cli.doctor_lines(info, frozen=True))
    assert "Speech model for voice typing (not downloaded yet). Fix: ProjectAway setup" in frozen


def test_a_full_drive_is_a_problem_with_how_much_to_free() -> None:
    info = _info(models_to_download=["whisper-large-v3-turbo"], download_mb=1620, disk_free_mb=400)
    lines = cli.doctor_lines(info)
    disk = next(ln for ln in lines if "disk space" in ln)
    assert disk.startswith("  PROBLEM  Not enough free disk space")
    assert "about 1.6 GB" in disk and "only 400 MB is free" in disk
    assert "free up at least 1.7 GB" in disk and disk.endswith("then run away setup")
    assert "2 thing(s) to fix (see Fix: above)." in lines


def test_enough_space_or_nothing_to_download_says_nothing_about_disk() -> None:
    roomy = _info(models_to_download=["whisper-small"], download_mb=485, disk_free_mb=20_000)
    assert not any("disk space" in ln for ln in cli.doctor_lines(roomy))
    done = _info(models_to_download=[], download_mb=0, disk_free_mb=10)  # a full drive, but nothing to fetch
    assert "Everything looks good." in cli.doctor_lines(done)
    unknown = _info(models_to_download=["whisper-small"], download_mb=485, disk_free_mb=None)  # could not tell
    assert not any("disk space" in ln for ln in cli.doctor_lines(unknown))


def test_cli_json_reports_downloads_and_free_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AWAY_CONFIG", str(tmp_path / "config.yaml"))
    from away.app import frozen, hardware

    monkeypatch.setattr(frozen, "missing_models", lambda cfg=None, models_dir=None: ["whisper-small"])
    monkeypatch.setattr(frozen, "setup_download_mb", lambda cfg, missing=None: 485.0 if missing else 0.0)
    monkeypatch.setattr(hardware, "disk_free_mb", lambda path=None: 123)
    assert cli.main(["doctor", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["models_to_download"] == ["whisper-small"]
    assert info["download_mb"] == 485 and info["disk_free_mb"] == 123
    assert "extras" in info and "models" in info  # the keys scripts already read are unchanged


def test_real_sizes_come_from_the_first_launch_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    from away.app import frozen, hardware

    cfg = cfgmod.AppConfig()
    cfg.voice.asr_model = "large-v3-turbo"
    monkeypatch.setattr(frozen, "missing_models", lambda cfg=None, models_dir=None: ["whisper-large-v3-turbo"])
    monkeypatch.setattr(hardware, "disk_free_mb", lambda path=None: 900)
    out = cli._doctor_downloads(cfg)
    assert out == {"models_to_download": ["whisper-large-v3-turbo"], "download_mb": 1620, "disk_free_mb": 900}


def test_a_failing_check_never_breaks_the_doctor(monkeypatch: pytest.MonkeyPatch) -> None:
    from away.app import frozen

    def boom(cfg: Any = None, models_dir: Any = None) -> list[str]:
        raise RuntimeError("no")

    monkeypatch.setattr(frozen, "missing_models", boom)
    out = cli._doctor_downloads(cfgmod.AppConfig())
    assert out == {"models_to_download": [], "download_mb": 0, "disk_free_mb": None}
