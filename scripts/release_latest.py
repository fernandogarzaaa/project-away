"""Should this release become GitHub's "Latest"? (v0.1.38)

GitHub marks the release published last as "Latest" by default, and the in-app updater reads
``releases/latest``. When an older release's build waits for a runner (v0.1.36's macOS job waited hours) it can
publish after a newer one and take "Latest", so people would be offered the older version.

This prints ``make_latest=true`` only when the tag is the highest stable version among the repo's tags, and
``make_latest=false`` otherwise (an older tag, or a pre-release such as v1.2.0-rc.1). With no tag list at all
(the lookup failed) it keeps GitHub's old behaviour: ``true``.

Usage in release.yml::

    git ls-remote --tags origin 'v*' | python3 scripts/release_latest.py "$GITHUB_REF_NAME" >> "$GITHUB_OUTPUT"
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable

_STABLE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)$")


def stable_version(tag: str) -> tuple[int, int, int] | None:
    """``v0.1.38`` -> (0, 1, 38); pre-releases and anything else -> None."""
    m = _STABLE.match(tag.strip())
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


def tags_from_ls_remote(lines: Iterable[str]) -> list[str]:
    """Tag names from ``git ls-remote --tags`` output (``<sha>\\trefs/tags/v0.1.37`` and its ``^{}`` line)."""
    out: list[str] = []
    for line in lines:
        ref = line.strip().split("\t")[-1].split(" ")[-1]
        if not ref.startswith("refs/tags/"):
            continue
        name = ref[len("refs/tags/") :].removesuffix("^{}")
        if name and name not in out:
            out.append(name)
    return out


def is_latest(tag: str, tags: Iterable[str]) -> bool:
    mine = stable_version(tag)
    if mine is None:
        return False  # a pre-release (or an odd tag) never takes "Latest"
    versions = [v for v in (stable_version(t) for t in tags) if v is not None]
    return not versions or mine >= max(versions)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: git ls-remote --tags origin 'v*' | release_latest.py <tag>", file=sys.stderr)
        return 2
    tag = args[0]
    tags = tags_from_ls_remote(sys.stdin)
    latest = is_latest(tag, tags)
    print(f"make_latest={'true' if latest else 'false'}")
    if not latest:
        print(f"{tag} is not the newest version; it will not be marked Latest.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
