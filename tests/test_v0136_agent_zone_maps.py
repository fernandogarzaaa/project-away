"""v0.1.36: agents can edit Gesture Studio's zone map ("ignore my hand in this part of the camera").

The last open item of the v0.1.20 Agent Link merge (registry.MERGE_TODO). Rules: rectangles in the mirrored preview
picture, never below a quarter of the picture where gestures work, never "low risk" (the person says Yes), and undo
puts the map back exactly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from away import config as cfgmod
from away.agentlink.changes import ChangeManager
from away.agentlink.registry import ChangeError, Op, apply_ops, domains, zones_list
from away.studio.zones import camera_key, lookup_map


def _cfg() -> cfgmod.AppConfig:
    return cfgmod.from_dict(None)[0]


def _map(cfg: cfgmod.AppConfig, profile: str = "default"):
    zm, _src = lookup_map(cfg.zones.maps, camera_key(cfg), profile)
    return zm


def test_ignore_adds_a_rectangle_for_the_primary_camera() -> None:
    cfg = _cfg()
    done = apply_ops(cfg, [Op("zones", "ignore", "map", [0.0, 0.5, 0.5, 1.0])])
    zm = _map(cfg)
    assert zm is not None and not zm.allowed(0.25, 0.75) and zm.allowed(0.75, 0.25)
    assert "Ignore gestures in" in done[0].text and "75%" in done[0].text
    assert done[0].low_risk is False
    assert done[0].inverse[0].op == "restore" and done[0].inverse[0].value is None


def test_allow_inside_an_ignored_area_and_per_profile() -> None:
    cfg = _cfg()
    apply_ops(
        cfg,
        [
            Op("zones", "ignore", "map", [0.0, 0.0, 0.5, 1.0], "default"),
            Op("zones", "allow", "map", [0.1, 0.1, 0.3, 0.3], "default"),
        ],
    )
    zm = _map(cfg)
    assert zm.allowed(0.2, 0.2) and not zm.allowed(0.4, 0.8)


def test_clear_removes_the_map() -> None:
    cfg = _cfg()
    apply_ops(cfg, [Op("zones", "ignore", "map", [0.0, 0.0, 0.5, 0.5])])
    apply_ops(cfg, [Op("zones", "clear", "map")])
    assert _map(cfg) is None and cfg.zones.maps == {}


@pytest.mark.parametrize(
    "value",
    [[0.0, 0.0, 0.9, 0.9], [0.0, 0.0, 1.0, 1.0]],
)
def test_an_agent_cannot_lock_the_hands_out(value: list[float]) -> None:
    cfg = _cfg()
    with pytest.raises(ChangeError, match="keep at least 25%"):
        apply_ops(cfg, [Op("zones", "ignore", "map", value)])
    assert cfg.zones.maps == {}


def test_many_small_ignores_cannot_lock_the_hands_out_either() -> None:
    cfg = _cfg()
    apply_ops(cfg, [Op("zones", "ignore", "map", [0.0, 0.0, 1.0, 0.4])])
    apply_ops(cfg, [Op("zones", "ignore", "map", [0.0, 0.4, 0.5, 1.0])])
    with pytest.raises(ChangeError, match="for gestures"):
        apply_ops(cfg, [Op("zones", "ignore", "map", [0.5, 0.4, 0.9, 1.0])])


@pytest.mark.parametrize(
    ("op", "value", "match"),
    [
        ("ignore", [0.5, 0.0, 0.2, 1.0], "left < right"),
        ("ignore", [0.0, 0.0, 0.02, 1.0], "at least 5%"),
        ("ignore", "bottom left", "between 0 and 1"),
        ("ignore", [0, 0, 1], "left < right"),
        ("erase", [0.0, 0.0, 0.5, 0.5], "ignore, allow, clear"),
    ],
)
def test_bad_values_are_refused_in_plain_words(op: str, value: object, match: str) -> None:
    with pytest.raises(ChangeError, match=match):
        apply_ops(_cfg(), [Op("zones", op, "map", value)])


def test_restore_is_undo_only() -> None:
    with pytest.raises(ChangeError, match="not a change an agent can make"):
        apply_ops(_cfg(), [Op("zones", "restore", "map", None)])


def test_listed_for_agents_with_current_share() -> None:
    cfg = _cfg()
    item = next(i for i in zones_list(cfg) if i["key"] == "map")
    assert item["kind"] == "zone_map" and item["value"]["works_in"] == 1.0 and item["value"]["map"] is None
    apply_ops(cfg, [Op("zones", "ignore", "map", [0.0, 0.0, 0.5, 1.0])])
    item = next(i for i in zones_list(cfg) if i["key"] == "map")
    assert item["value"]["works_in"] == 0.5 and item["value"]["map"] is not None
    assert set(domains()["zones"].ops) >= {"ignore", "allow", "clear"}


def test_saved_undone_and_the_file_still_loads(tmp_path: Path) -> None:
    cfgp = tmp_path / "config.yaml"
    cm = ChangeManager(tmp_path / "al", lambda: cfgp)
    first = cm.apply([Op("zones", "ignore", "map", [0.0, 0.0, 0.5, 0.5])], who="agent")
    cm.apply([Op("zones", "ignore", "map", [0.5, 0.5, 1.0, 1.0])], who="agent")
    cfg, _ = cfgmod.load(cfgp)
    zm = _map(cfg)
    assert not zm.allowed(0.25, 0.25) and not zm.allowed(0.75, 0.75)
    cm.undo_last()
    cfg, _ = cfgmod.load(cfgp)
    zm = _map(cfg)
    assert not zm.allowed(0.25, 0.25) and zm.allowed(0.75, 0.75)
    cm.undo_batch(first["batch"])
    cfg, _ = cfgmod.load(cfgp)
    assert _map(cfg) is None
