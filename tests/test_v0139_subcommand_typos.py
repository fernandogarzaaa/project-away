"""v0.1.39: a misspelt word after a command (``away voice mod``) gets "Did you mean: away voice mode?" and the
words that command takes, in plain lines, instead of argparse's usage block and "invalid choice: ... (choose
from ...)". 0.1.38 did this for the command itself only."""

from __future__ import annotations

import pytest

from away import cli


def _err(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    try:
        rc = cli.main(argv)
    except SystemExit as e:  # argparse's own error path (the old behaviour)
        rc = int(e.code or 0)
    return rc, capsys.readouterr().err


def test_misspelt_action_gets_did_you_mean(capsys: pytest.CaptureFixture[str]) -> None:
    rc, err = _err(["voice", "mod"], capsys)
    assert rc == 2
    lines = err.splitlines()
    assert lines[0] == "away voice: there is no 'mod'."
    assert lines[1] == "Did you mean: away voice mode?"
    assert lines[2].startswith("away voice takes: show, mode, wake-word")
    assert lines[3] == "More help: away voice --help"
    assert "invalid choice" not in err and "usage:" not in err


def test_wrong_case_is_pointed_at_the_right_word(capsys: pytest.CaptureFixture[str]) -> None:
    rc, err = _err(["gaze", "Status"], capsys)
    assert rc == 2 and "Did you mean: away gaze status?" in err


def test_nested_commands_list_their_words(capsys: pytest.CaptureFixture[str]) -> None:
    rc, err = _err(["agent", "whoo"], capsys)
    assert rc == 2 and "Did you mean: away agent who" in err
    assert "away agent takes:" in err and "status" in err


def test_nonsense_lists_the_words_without_a_guess(capsys: pytest.CaptureFixture[str]) -> None:
    rc, err = _err(["config", "zzqx"], capsys)
    assert rc == 2 and "Did you mean" not in err
    assert "away config takes: show, path, init" in err


def test_good_words_values_and_options_are_left_to_argparse() -> None:
    parser = cli.build_parser()
    assert cli.command_help(["voice", "mode", "toggle"], parser) is None
    assert cli.command_help(["voice", "--config", "x", "mode"], parser) is None
    assert cli.command_help(["voice", "-h"], parser) is None
    assert cli.command_help(["config"], parser) is None  # optional word, default show
    assert cli.command_help(["doctor", "--json"], parser) is None
    assert cli.command_help(["replay", "anything.awayrec"], parser) is None  # free value, no fixed words
