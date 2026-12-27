"""v0.1.38: "Who can see what" (`away agent who`): every permission in plain words with the agents that hold it."""

from __future__ import annotations

import argparse

import pytest

from away.agentlink import cli, host, perms


def _agents() -> list[dict[str, object]]:
    return [
        {"name": "Claude", "scopes": ["read", "diagnose", "snapshots"]},
        {"name": "Cursor", "scopes": ["read", "tune"]},
        {"name": "Claude", "scopes": ["read", "snapshots"]},  # paired twice: listed once
    ]


def test_every_permission_is_listed_in_ui_order_with_its_holders() -> None:
    rows = perms.who_can(_agents())
    assert [label for label, _ in rows] == [p.label for p in perms.PERMISSIONS]
    got = dict(rows)
    assert got["See my gestures"] == ["Claude", "Cursor"]
    assert got["See my camera when I allow"] == ["Claude"]
    assert got["Change my settings"] == ["Cursor"]
    assert got["Let it use my computer"] == []
    assert got["See my screen when I allow"] == []


def test_read_counts_even_when_missing_from_saved_scopes() -> None:
    assert dict(perms.who_can([{"name": "Old agent", "scopes": []}]))["See my gestures"] == ["Old agent"]


def test_lines_say_nobody_and_handle_no_agents() -> None:
    lines = perms.who_can_lines(_agents())
    assert "Let it use my computer: nobody" in lines
    assert "See my camera when I allow: Claude" in lines
    only = perms.who_can_lines([])
    assert len(only) == 1 and "No AI agent is connected" in only[0]


def _ns(action: str) -> argparse.Namespace:
    return argparse.Namespace(action=action, value=None, rest=[], scopes="read,diagnose", local=False, relay=None)


def test_cli_who_with_app_running(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(host, "host_alive", lambda: True)
    monkeypatch.setattr(host, "read_state", lambda: {"agents": _agents()})
    assert cli.cmd_agent(_ns("who")) == 0
    out = capsys.readouterr().out
    assert "Who can see what" in out
    assert "Let it use my computer: nobody" in out
    assert "Change my settings: Cursor" in out
    assert "revoke" in out


def test_cli_who_with_app_stopped(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(host, "host_alive", lambda: False)
    assert cli.cmd_agent(_ns("who")) == 0
    assert "not running" in capsys.readouterr().out


def test_who_is_a_cli_choice() -> None:
    parser = argparse.ArgumentParser()
    cli.add_parsers(parser.add_subparsers())
    ns = parser.parse_args(["agent", "who"])
    assert ns.action == "who"
