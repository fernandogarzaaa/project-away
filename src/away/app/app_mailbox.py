"""Small messages from the Settings window to the running app (separate processes), v0.1.37.

Same idea as :mod:`away.app.camera_share`: files in the data folder, no sockets, nothing leaves the PC.
A sender drops one small JSON file per message into ``<data>/app-mailbox/``; the running app reads and removes
them about once a second and publishes each one on its event bus.

Only the topics in :data:`ALLOWED` are delivered, so a stray file can never make the app do anything else.
A message older than :data:`MAX_AGE_S` (the app was not running when it was sent) is dropped, not replayed later.

Today: Gesture Studio's "That was wrong" button -> ``feedback.wrong`` (the same event the spoken "that was wrong"
raises), so connected agents and the misfire detector hear about it.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

FOLDER = "app-mailbox"
ALLOWED = frozenset({"feedback.wrong"})
MAX_AGE_S = 30.0
MAX_FILES = 50  # read at most this many per pass (a flood cannot stall the app)
MAX_BYTES = 4096


def folder(data_dir: Path | None = None) -> Path:
    if data_dir is None:
        from away import paths

        data_dir = paths.data_dir()
    return Path(data_dir) / FOLDER


def post(
    topic: str, data: dict[str, Any] | None = None, data_dir: Path | None = None, now: float | None = None
) -> bool:
    """Leave ``topic`` for the running app. Returns False (and does nothing) for a topic it would not deliver or
    when the folder cannot be written. Never raises."""
    if topic not in ALLOWED:
        return False
    at = time.time() if now is None else now
    d = folder(data_dir)
    name = f"{int(at * 1000):015d}-{secrets.token_hex(4)}.json"
    tmp = d / f".{name}.tmp"  # a reader skips dot files, so it never sees half a message
    try:
        d.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({"topic": topic, "at": at, "data": dict(data or {})}), encoding="utf-8")
        os.replace(tmp, d / name)
    except (OSError, TypeError, ValueError):
        with contextlib.suppress(OSError):
            tmp.unlink()
        return False
    return True


def drain(data_dir: Path | None = None, now: float | None = None) -> list[tuple[str, dict[str, Any]]]:
    """Take the waiting messages, oldest first, as ``(topic, data)``. Every file read is removed (stale, unknown
    or unreadable ones too), so a bad file is never read twice. Never raises."""
    t = time.time() if now is None else now
    d = folder(data_dir)
    try:
        files = sorted(p for p in d.iterdir() if p.suffix == ".json" and not p.name.startswith("."))
    except OSError:
        return []
    out: list[tuple[str, dict[str, Any]]] = []
    for p in files[:MAX_FILES]:
        try:
            raw = p.read_bytes()[: MAX_BYTES + 1]
        except OSError:
            continue  # being written or locked (Windows): try again next pass
        with contextlib.suppress(OSError):
            p.unlink()
        if len(raw) > MAX_BYTES:
            continue
        try:
            msg = json.loads(raw.decode("utf-8"))
            topic, at, data = str(msg["topic"]), float(msg.get("at") or 0.0), msg.get("data") or {}
        except (ValueError, KeyError, TypeError, AttributeError, UnicodeDecodeError):
            continue
        if topic not in ALLOWED or not isinstance(data, dict) or not (t - MAX_AGE_S <= at <= t + 5.0):
            continue
        out.append((topic, {str(k): v for k, v in data.items()}))
    return out


def deliver(publish: Callable[[str, dict[str, Any]], Any], data_dir: Path | None = None) -> int:
    """Drain the mailbox into ``publish`` (the app's ``bus.publish``). Returns how many were delivered."""
    n = 0
    for topic, data in drain(data_dir):
        with contextlib.suppress(Exception):
            publish(topic, data)
            n += 1
    return n
