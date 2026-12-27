"""Permissions an agent can hold, in plain language for the UI and as short scope names for the code.

The UI never says "scope": it shows :data:`PERMISSIONS` labels with an icon and a toggle. ``read`` is always
granted (an agent that cannot see anything is not connected). Everything that shows the user's camera or screen
or touches their computer is off by default and needs its own toggle.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

READ = "read"  # status, gestures, landmarks, health, config (redacted), context
DIAGNOSE = "diagnose"  # camera checks and speed benchmarks (run them, read their results)
# v0.1.24 hardening: taking logs, landmark recordings and diagnostics bundles off the PC is its own permission, off
# by default. Agents connected before it existed do not get it (their saved permissions simply lack it).
SHARE_LOGS = "share_logs"
TUNE = "tune"  # change settings, zones, bindings, profiles, presets, preferences (undoable)
SNAPSHOTS = "snapshots"  # one camera still at a time, each one flashes an on-screen indicator
SCREEN = "screen"  # one screenshot or a low-fps screen view, with the same indicator
CONTROL = "control"  # use the mouse/keyboard; approved on the PC every session, expires, takeover pauses it

ALL = (READ, DIAGNOSE, SHARE_LOGS, TUNE, SNAPSHOTS, SCREEN, CONTROL)
DEFAULT = frozenset({READ, DIAGNOSE})


@dataclass(frozen=True)
class Permission:
    scope: str
    label: str  # what the user sees
    icon: str  # a symbol Tk can draw everywhere (no emoji fonts needed)
    default: bool
    locked: bool = False  # always on, the toggle is greyed out
    advanced: bool = False  # shown only under "Advanced"
    help: str = ""


PERMISSIONS: tuple[Permission, ...] = (
    Permission(READ, "See my gestures", "\u261d", True, locked=True, help="What your hands, face and voice do."),
    Permission(SNAPSHOTS, "See my camera when I allow", "\u25c9", False, help="One still photo at a time."),
    Permission(SCREEN, "See my screen when I allow", "\u25a3", False, help="Screenshots, never sound."),
    Permission(TUNE, "Change my settings", "\u2699", False, help="Every change can be undone."),
    Permission(CONTROL, "Let it use my computer", "\u2328", False, help="You approve it each time. Move to stop."),
    Permission(
        DIAGNOSE, "Run camera and speed checks", "\u2695", True, advanced=True, help="Shows the results right here."
    ),
    Permission(
        SHARE_LOGS,
        "Share my logs and recordings",
        "\u2709",
        False,
        help="Logs, hand-movement recordings and problem reports. Passwords and keys are hidden.",
    ),
)
BY_SCOPE = {p.scope: p for p in PERMISSIONS}


def normalize(scopes: Iterable[str] | str | None) -> frozenset[str]:
    """Scope names from a list or a comma-separated string; ``read`` is always added. Unknown names raise."""
    if scopes is None:
        return DEFAULT
    items = [s.strip().lower() for s in (scopes.split(",") if isinstance(scopes, str) else scopes)]
    items = [s for s in items if s]
    bad = [s for s in items if s not in ALL]
    if bad:
        raise ValueError(f"unknown permission(s) {', '.join(bad)}; use {', '.join(ALL)}")
    return frozenset({READ, *items})


def describe(scopes: Iterable[str], verbose: bool = False) -> list[str]:
    """Plain-language lines for an approval prompt, in UI order.

    ``verbose=True`` appends each permission's plain-language ``help`` text
    (proposal #18: the Allow/Deny pairing prompt says what each permission
    means, in words a non-technical person understands).
    """
    have = set(scopes)
    if not verbose:
        return [p.label for p in PERMISSIONS if p.scope in have]
    return [f"{p.label}: {p.help}" if p.help else p.label for p in PERMISSIONS if p.scope in have]


def to_list(scopes: Iterable[str]) -> list[str]:
    have = set(scopes)
    return [s for s in ALL if s in have]


def who_can(agents: Iterable[dict[str, object]]) -> list[tuple[str, list[str]]]:
    """v0.1.38 "Who can see what": for each permission, in UI order, the names of the agents that hold it.

    ``agents`` are the public agent records the running app reports (each with ``name`` and ``scopes``). Names
    keep the order they arrive in, and a name is listed once per permission. A permission nobody holds gets an
    empty list, so the person can see at a glance that, for example, nobody can see their camera.
    """
    rows: list[tuple[str, list[str]]] = []
    agents = list(agents)
    for p in PERMISSIONS:
        names: list[str] = []
        for a in agents:
            raw = a.get("scopes") or ()
            scopes = {str(s) for s in raw} if isinstance(raw, (list, tuple, set, frozenset)) else set()
            if p.scope == READ:
                scopes.add(READ)  # read is always granted to a connected agent
            name = str(a.get("name") or "AI agent")
            if p.scope in scopes and name not in names:
                names.append(name)
        rows.append((p.label, names))
    return rows


def who_can_lines(agents: Iterable[dict[str, object]]) -> list[str]:
    """Plain words for ``away agent who``: one line per permission, "nobody" when no agent holds it."""
    agents = list(agents)
    if not agents:
        return ["No AI agent is connected, so none of them can see or do anything on this computer."]
    return [f"{label}: {', '.join(names) if names else 'nobody'}" for label, names in who_can(agents)]
