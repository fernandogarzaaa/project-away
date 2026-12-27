"""v0.1.39: ``away voice`` and ``away profile`` explain a bad value in plain words: "needs a number from 0 to 1,
for example ..." instead of "could not convert string to float: 'abc'", the words a setting takes with a
"did you mean", and why the default profile cannot be removed."""

from __future__ import annotations

from pathlib import Path

import pytest

from away import cli
from away import config as C


@pytest.fixture
def cfgfile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    p = tmp_path / "cfg" / "config.yaml"
    monkeypatch.setenv("AWAY_CONFIG", str(p))
    return p


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    rc = cli.main(list(argv))
    return rc, capsys.readouterr().err


def test_words_where_a_number_belongs(cfgfile: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, err = _run(capsys, "voice", "sensitivity", "abc")
    assert rc == 2
    assert err.strip() == (
        "error: away voice sensitivity needs a number from 0 to 1, for example: away voice sensitivity 0.5 "
        "(you typed 'abc')"
    )
    rc, err = _run(capsys, "voice", "agent-pause-ms", "fast")
    assert rc == 2 and "needs a number from 150 to 1500" in err and "could not convert" not in err


def test_numbers_out_of_range_and_nan(cfgfile: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, err = _run(capsys, "voice", "listen-seconds", "-3")
    assert rc == 2 and "away voice listen-seconds needs a number from 3 to 30" in err and "[3.0" not in err
    rc, err = _run(capsys, "voice", "sensitivity", "nan")
    assert rc == 2 and "needs a number" in err
    assert not cfgfile.exists()  # nothing saved


def test_good_numbers_still_save_and_comma_decimals_work(cfgfile: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(capsys, "voice", "sensitivity", "0,7")[0] == 0
    assert _run(capsys, "voice", "agent-pause-ms", "400.4")[0] == 0
    v = C.load(cfgfile)[0].voice
    assert v.vad_sensitivity == pytest.approx(0.7) and v.agent_end_silence_ms == 400


def test_ranges_match_the_settings_checks() -> None:
    for _action, (attr, _kind, lo, hi, example) in cli.VOICE_NUMBERS.items():
        cfg = C.AppConfig()
        setattr(cfg.voice, attr, type(getattr(cfg.voice, attr))(example))
        C.validate(cfg)
        for bad in (lo - 1, hi + 1):
            setattr(cfg.voice, attr, type(getattr(cfg.voice, attr))(bad))
            with pytest.raises(ValueError):
                C.validate(cfg)
        for good in (lo, hi):
            setattr(cfg.voice, attr, type(getattr(cfg.voice, attr))(good))
            C.validate(cfg)


def test_word_settings_list_what_they_take(cfgfile: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc, err = _run(capsys, "voice", "mode", "push-to-talk")
    assert rc == 2
    assert "away voice mode can be always_on, push_to_talk or toggle (you typed 'push-to-talk')" in err
    assert "Did you mean: away voice mode push_to_talk?" in err
    rc, err = _run(capsys, "voice", "conversational", "maybe")
    assert rc == 2 and "can be on or off" in err


def test_profile_names_get_did_you_mean(cfgfile: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(capsys, "profile", "new", "gaming", "--apps", "game.exe")[0] == 0
    rc, err = _run(capsys, "profile", "use", "gamng")
    assert rc == 2 and "there is no profile called 'gamng'. Did you mean 'gaming'?" in err
    rc, err = _run(capsys, "profile", "remove", "default")
    assert rc == 2 and "'default' profile cannot be removed" in err and "away bindings reset" in err
