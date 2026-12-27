"""v0.1.37: Gesture Studio's "That was wrong" button reaches the running app.

The button lives in the Settings window, a separate process from the tray app, so it only saved a 'no gesture'
example. The spoken "that was wrong" already raised ``feedback.wrong`` in the app (agents and the misfire
detector hear it). Now the button leaves a message in <data>/app-mailbox/ and the running app publishes it as
the same ``feedback.wrong`` event.
"""

from __future__ import annotations

import json
import queue
import time
from pathlib import Path
from typing import Any

from away import paths
from away.app import app_mailbox as mb
from away.events import EventBus


def test_post_then_drain_delivers_once_oldest_first(tmp_path: Path) -> None:
    now = time.time()
    assert mb.post("feedback.wrong", {"source": "a"}, tmp_path, now=now - 2)
    assert mb.post("feedback.wrong", {"source": "b"}, tmp_path, now=now - 1)
    assert mb.drain(tmp_path, now=now) == [("feedback.wrong", {"source": "a"}), ("feedback.wrong", {"source": "b"})]
    assert mb.drain(tmp_path, now=now) == []
    assert list(mb.folder(tmp_path).iterdir()) == []


def test_only_allowed_topics_are_sent_or_delivered(tmp_path: Path) -> None:
    assert not mb.post("app.quit", {}, tmp_path)
    assert not mb.folder(tmp_path).exists()
    d = mb.folder(tmp_path)
    d.mkdir(parents=True)
    (d / "000-x.json").write_text(json.dumps({"topic": "app.quit", "at": time.time(), "data": {}}), "utf-8")
    assert mb.drain(tmp_path) == []
    assert list(d.iterdir()) == []  # removed, never read twice


def test_stale_broken_big_and_half_written_messages_are_dropped(tmp_path: Path) -> None:
    now = time.time()
    mb.post("feedback.wrong", {}, tmp_path, now=now - mb.MAX_AGE_S - 1)  # the app was not running then
    d = mb.folder(tmp_path)
    (d / "001-broken.json").write_text("{nope", "utf-8")
    (d / "002-list.json").write_text(json.dumps({"topic": "feedback.wrong", "at": now, "data": [1]}), "utf-8")
    (d / "003-big.json").write_text(json.dumps({"topic": "feedback.wrong", "at": now, "data": {"x": "y" * 9000}}))
    (d / ".004-half.json.tmp").write_text("{", "utf-8")  # still being written by the sender
    (d / "005-future.json").write_text(json.dumps({"topic": "feedback.wrong", "at": now + 3600}), "utf-8")
    assert mb.drain(tmp_path, now=now) == []
    assert [p.name for p in d.iterdir()] == [".004-half.json.tmp"]


def test_post_never_raises_when_the_folder_cannot_be_made(tmp_path: Path) -> None:
    (tmp_path / mb.FOLDER).write_text("a file where the folder should be", "utf-8")
    assert mb.post("feedback.wrong", {}, tmp_path) is False
    assert mb.drain(tmp_path) == []


def test_deliver_publishes_on_the_bus_and_skips_a_failing_publish(tmp_path: Path) -> None:
    bus = EventBus()
    got: list[tuple[str, dict[str, Any]]] = []
    bus.subscribe("feedback.wrong", lambda ev: got.append((ev.topic, dict(ev.data))))
    mb.post("feedback.wrong", {"source": "gesture-studio"}, tmp_path)
    assert mb.deliver(bus.publish, tmp_path) == 1
    assert got == [("feedback.wrong", {"source": "gesture-studio"})]

    def boom(topic: str, data: dict[str, Any]) -> None:
        raise RuntimeError("bus closed")

    mb.post("feedback.wrong", {}, tmp_path)
    assert mb.deliver(boom, tmp_path) == 0


def test_running_app_checks_the_mailbox_with_its_config_watch() -> None:
    from away.app.runner import AwayApp

    class Fake:
        def __init__(self) -> None:
            self.bus = EventBus()

    fake = Fake()
    seen: list[str] = []
    fake.bus.subscribe("feedback.wrong", lambda ev: seen.append(ev.topic))
    mb.post("feedback.wrong", {"source": "gesture-studio"})  # default data folder (the test's own, see conftest)
    AwayApp._deliver_mailbox(fake)  # type: ignore[arg-type]
    assert seen == ["feedback.wrong"]
    import inspect

    src = inspect.getsource(AwayApp._watch_config)
    assert "self._deliver_mailbox()" in src


def test_studio_button_posts_feedback_wrong_for_the_app() -> None:
    from away.studio.ui import StudioTab

    class Fake:
        def __init__(self) -> None:
            self.cmd: queue.Queue[dict[str, Any]] = queue.Queue()

        def running(self) -> bool:
            return True

    fake = Fake()
    StudioTab._wrong(fake)  # type: ignore[arg-type]
    assert fake.cmd.get_nowait() == {"cmd": "wrong"}
    assert mb.drain(paths.data_dir()) == [("feedback.wrong", {"source": "gesture-studio"})]


def test_agent_link_turns_it_into_a_misfire_like_the_spoken_one() -> None:
    from away.agentlink.detectors import MISFIRE_TOPICS

    assert "feedback.wrong" in MISFIRE_TOPICS and "feedback.wrong" in mb.ALLOWED
