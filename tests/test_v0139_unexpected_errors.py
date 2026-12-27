"""v0.1.39: when an ``away`` command hits an error nobody planned for, it prints two plain lines (what stopped,
where the details are, how to send them) and exits 1, instead of a Python traceback. The traceback still goes
to crash.log. Ctrl+C prints "Stopped." (exit 130). AWAY_DEBUG=1 brings the traceback back."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from away import cli
from away.app import crashlog


def _boom(args: Any) -> int:
    raise RuntimeError("the camera list came back empty\nsecond line")


def _crash_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    log = tmp_path / "logs" / "crash.log"
    log.parent.mkdir(parents=True)
    fh = log.open("a", encoding="utf-8")
    monkeypatch.setitem(crashlog._state, "file", fh)
    monkeypatch.setattr(crashlog, "crash_log_path", lambda folder=None: log)
    return log


def test_unexpected_error_is_plain_words_and_logged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("AWAY_DEBUG", raising=False)
    log = _crash_file(tmp_path, monkeypatch)
    monkeypatch.setattr(cli, "cmd_hardware", _boom)
    rc = cli.main(["hardware"])
    err = capsys.readouterr().err
    assert rc == 1
    lines = err.splitlines()
    assert lines[0] == (
        "Sorry, 'away hardware' stopped because of a problem it did not expect: the camera list came back empty"
    )
    assert lines[1] == f"The details are saved in {log}"
    assert "away diagnose bundle" in err and "AWAY_DEBUG=1" in err
    assert "Traceback" not in err and "second line" not in err
    text = log.read_text(encoding="utf-8")
    assert "Uncaught exception" in text and "Traceback" in text and "RuntimeError" in text and "_boom" in text


def test_without_a_crash_log_it_still_says_what_to_do(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("AWAY_DEBUG", raising=False)
    monkeypatch.setitem(crashlog._state, "file", None)
    monkeypatch.setattr(cli, "cmd_hardware", _boom)
    assert cli.main(["hardware"]) == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err and "saved in" not in err and "away diagnose bundle" in err


def test_ctrl_c_says_stopped(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def interrupted(args: Any) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "cmd_hardware", interrupted)
    assert cli.main(["hardware"]) == 130
    assert capsys.readouterr().err.strip() == "Stopped."


def test_away_debug_shows_the_real_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWAY_DEBUG", "1")
    monkeypatch.setattr(cli, "cmd_hardware", _boom)
    with pytest.raises(RuntimeError, match="camera list"):
        cli.main(["hardware"])


def test_long_or_empty_messages_stay_one_short_line() -> None:
    long = cli.unexpected_error_lines(ValueError("x" * 500), "doctor", None)
    assert len(long[0]) < 260 and long[0].endswith("...")
    empty = cli.unexpected_error_lines(KeyError(), "doctor", None)
    assert empty[0].endswith("problem it did not expect: KeyError")
