"""v0.1.38: `away` with no command, or a misspelt one, gets a short plain-words answer instead of argparse's
wall of 40 command names."""

from __future__ import annotations

import pytest

from away import cli


def _run(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    rc = cli.main(argv)
    return rc, capsys.readouterr().err


def test_a_misspelt_command_gets_did_you_mean(capsys: pytest.CaptureFixture[str]) -> None:
    rc, err = _run(["doctr"], capsys)
    assert rc == 2
    assert err.splitlines() == [
        "away: there is no command 'doctr'.",
        "Did you mean: away doctor?",
        "See every command: away --help",
    ]
    assert "invalid choice" not in err and "{setup,run" not in err


def test_everyday_words_point_at_the_right_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert "Did you mean: away tray" in _run(["start"], capsys)[1]
    assert "Did you mean: away doctor" in _run(["checkup"], capsys)[1]
    assert "Did you mean: away --help?" in _run(["help"], capsys)[1]
    assert "Did you mean: away setup" in _run(["install"], capsys)[1]


def test_no_command_shows_a_few_examples(capsys: pytest.CaptureFixture[str]) -> None:
    rc, err = _run([], capsys)
    assert rc == 2
    assert err.startswith("away needs a command, for example:")
    assert "away tray" in err and "away doctor" in err and "away --help" in err
    assert len(err.splitlines()) == 4


def test_nonsense_gets_examples_not_a_guess(capsys: pytest.CaptureFixture[str]) -> None:
    rc, err = _run(["zzqx"], capsys)
    assert rc == 2 and "Did you mean" not in err and "away tray" in err
    assert err.count("away --help") == 1


def test_real_commands_and_flags_are_untouched(capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli.build_parser()
    assert cli.command_help(["doctor", "--json"], parser) is None
    assert cli.command_help(["--help"], parser) is None
    assert cli.command_help(["--version"], parser) is None
    assert cli.command_help(["config", "show"], parser) is None
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0
    assert cli.main(["doctor", "--json"]) == 0
