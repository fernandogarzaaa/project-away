"""v0.1.37: Settings > Live agent shows the last wake attempts.

"Hey <name>" attempts ("Sent to Sunday", "Too late for Sunday: ...", "Not sent to ...") were kept only in the
running app's memory (tray notice, Agent Link status). The Settings window is another process, so the running
app now keeps the last 20 in <data>/liveagent/attempts.json and the Live agent tab lists the newest ones.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from away.liveagent import keys
from away.liveagent import settings as st
from away.liveagent.integrate import (
    ATTEMPTS_FILE,
    LiveAgentHost,
    attempts_path,
    load_attempts,
    save_attempts,
)


class _App:
    cfg = None


def _host(tmp_path: Path, enabled: bool = True) -> LiveAgentHost:
    host = LiveAgentHost(_App(), tmp_path)
    st.save(
        st.LiveSettings(
            enabled=enabled, name="Sunday", providers=[st.ProviderConfig("opencode_free", "opencode_free")]
        ),
        host.watcher.path,
    )
    host.watcher.poll()
    host._show = lambda text: None  # type: ignore[method-assign]
    return host


def _panel(tmp_path: Path):
    from away.liveagent.gui import LivePanel

    return LivePanel(tmp_path, keys.KeyStore(keys.MemoryBackend()))


def test_running_app_writes_its_attempts_where_settings_reads_them(tmp_path: Path) -> None:
    host = _host(tmp_path)
    host.note_attempt("expired", "", "the listening window had closed")
    host.note_attempt("sent", "live-agent")
    p = attempts_path(tmp_path)
    assert p == tmp_path / "liveagent" / ATTEMPTS_FILE and p.exists()
    rows = json.loads(p.read_text(encoding="utf-8"))
    assert [r["kind"] for r in rows] == ["expired", "sent"]
    assert set(rows[0]) == {"at", "kind", "text"}  # no target ids or anything else on disk
    texts = [a["text"] for a in load_attempts(tmp_path)]
    assert texts[0] == "Sent to Sunday"  # newest first
    assert texts[1].startswith("Too late for Sunday")


def test_equal_times_keep_the_order_they_happened_in(tmp_path: Path) -> None:
    """Windows CI 2026-12-27: two attempts in one clock tick came out oldest first. The file order breaks ties."""
    rows = [
        {"at": 100.0, "kind": "expired", "text": "Too late for Sunday"},
        {"at": 100.0, "kind": "sent", "text": "Sent to Sunday"},
        {"at": 99.0, "kind": "sent", "text": "older, written out of order"},
    ]
    save_attempts(tmp_path, rows)
    assert [a["text"] for a in load_attempts(tmp_path)] == [
        "Sent to Sunday",
        "Too late for Sunday",
        "older, written out of order",
    ]


def test_nothing_is_written_while_the_live_agent_is_off(tmp_path: Path) -> None:
    host = _host(tmp_path, enabled=False)
    host.note_attempt("expired", "", "late")
    assert not attempts_path(tmp_path).exists()


def test_the_file_keeps_only_the_last_twenty(tmp_path: Path) -> None:
    host = _host(tmp_path)
    for _ in range(25):
        host.note_attempt("sent", "live-agent")
    assert len(json.loads(attempts_path(tmp_path).read_text(encoding="utf-8"))) == 20
    assert len(load_attempts(tmp_path, 50)) == 20
    assert len(load_attempts(tmp_path)) == 10


def test_missing_or_broken_file_reads_as_no_attempts(tmp_path: Path) -> None:
    assert load_attempts(tmp_path) == []
    p = attempts_path(tmp_path)
    p.parent.mkdir(parents=True)
    p.write_text("{not json", encoding="utf-8")
    assert load_attempts(tmp_path) == []
    p.write_text(json.dumps({"a": 1}), encoding="utf-8")
    assert load_attempts(tmp_path) == []
    p.write_text(json.dumps([{"text": "ok", "at": "x"}, {"kind": "no text"}, 3]), encoding="utf-8")
    assert load_attempts(tmp_path) == [{"at": 0.0, "kind": "", "text": "ok"}]


def test_a_failed_write_does_not_raise(tmp_path: Path) -> None:
    blocker = tmp_path / "liveagent"
    blocker.write_text("a file where the folder should be", encoding="utf-8")
    save_attempts(tmp_path, [{"at": time.time(), "kind": "sent", "text": "Sent to Sunday"}])  # no exception
    assert blocker.is_file()


def test_live_agent_tab_lists_them_newest_first_with_a_time(tmp_path: Path) -> None:
    panel = _panel(tmp_path)
    assert panel.attempts_text().startswith("No wake attempts yet.") and "Hey " in panel.attempts_text()
    now = time.time()
    save_attempts(
        tmp_path,
        [
            {"at": now - 86400 * 3, "kind": "dropped", "text": "Not sent to Hark: no agent"},
            {"at": now - 5, "kind": "expired", "text": "Too late for Sunday"},
            {"at": now, "kind": "sent", "text": "Sent to Sunday"},
        ],
    )
    rows = panel.recent_attempts()
    assert [r["text"] for r in rows] == ["Sent to Sunday", "Too late for Sunday", "Not sent to Hark: no agent"]
    assert len(rows[0]["time"]) == 8 and rows[0]["time"].count(":") == 2  # today: HH:MM:SS
    assert rows[2]["time"] and rows[2]["time"] != rows[0]["time"]  # an older day shows its date
    lines = panel.attempts_text().splitlines()
    assert len(lines) == 3 and lines[0].endswith("Sent to Sunday")
