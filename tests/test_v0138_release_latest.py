"""v0.1.38: an older release that publishes late (v0.1.36's macOS build waited hours for a runner) must not become
GitHub's "Latest", because the in-app updater reads releases/latest."""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "release_latest.py"


def _mod():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("release_latest", SCRIPT)
    assert spec and spec.loader
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


LS_REMOTE = """\
1111111111111111111111111111111111111111\trefs/tags/v0.1.9
2222222222222222222222222222222222222222\trefs/tags/v0.1.36
3333333333333333333333333333333333333333\trefs/tags/v0.1.36^{}
4444444444444444444444444444444444444444\trefs/tags/v0.1.37
5555555555555555555555555555555555555555\trefs/tags/v0.1.37^{}
6666666666666666666666666666666666666666\trefs/tags/v0.2.0-rc.1
"""


def test_reads_tag_names_from_ls_remote() -> None:
    tags = _mod().tags_from_ls_remote(LS_REMOTE.splitlines())
    assert tags == ["v0.1.9", "v0.1.36", "v0.1.37", "v0.2.0-rc.1"]


def test_an_older_release_published_late_is_not_latest() -> None:
    m = _mod()
    tags = m.tags_from_ls_remote(LS_REMOTE.splitlines())
    assert m.is_latest("v0.1.36", tags) is False  # what happened on 2026-12-27
    assert m.is_latest("v0.1.37", tags) is True


def test_versions_compare_as_numbers_not_text() -> None:
    m = _mod()
    assert m.is_latest("v0.1.10", ["v0.1.9", "v0.1.10"]) is True
    assert m.is_latest("v0.1.9", ["v0.1.9", "v0.1.10"]) is False


def test_pre_releases_never_take_latest_and_do_not_block_it() -> None:
    m = _mod()
    assert m.is_latest("v0.2.0-rc.1", ["v0.1.37", "v0.2.0-rc.1"]) is False
    assert m.is_latest("v0.1.38", ["v0.1.37", "v0.1.38", "v0.2.0-rc.1"]) is True


def test_no_tag_list_keeps_the_old_behaviour() -> None:
    assert _mod().is_latest("v0.1.38", []) is True  # the lookup failed: GitHub's default (Latest)


def test_main_prints_a_github_output_line(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    m = _mod()
    monkeypatch.setattr("sys.stdin", io.StringIO(LS_REMOTE))
    assert m.main(["v0.1.36"]) == 0
    out = capsys.readouterr()
    assert out.out.strip() == "make_latest=false" and "not the newest" in out.err
    monkeypatch.setattr("sys.stdin", io.StringIO(LS_REMOTE))
    assert m.main(["v0.1.37"]) == 0
    assert capsys.readouterr().out.strip() == "make_latest=true"


def test_release_workflow_passes_the_answer_to_the_release_step() -> None:
    yml = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    publish = yml[yml.index("\n  publish:") :]
    sparse = publish[publish.index("sparse-checkout:") : publish.index("sparse-checkout-cone-mode")]
    assert "scripts/release_latest.py" in sparse  # the publish job checks out only what it lists
    assert "id: latest" in publish
    assert "git ls-remote --tags origin 'v*' | python3 scripts/release_latest.py \"$GITHUB_REF_NAME\"" in publish
    assert '>> "$GITHUB_OUTPUT"' in publish
    gh_release = publish[publish.index("softprops/action-gh-release") :]
    assert "make_latest: ${{ steps.latest.outputs.make_latest }}" in gh_release
    assert publish.index("id: latest") < publish.index("softprops/action-gh-release")
