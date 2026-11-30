"""Stamp blog and top-level docs metadata from full Git history and Cargo.toml.

Run after committing content: uv run python scripts/docs/stamp_dates.py
Check without writes: uv run python scripts/docs/stamp_dates.py --check

Existing publication dates stay unchanged. Missing dates use the first Git record.
Updated dates use the latest content change, excluding date/version-only commits.
Dates use UTC. Versions describe the current documentation build, not a claim
that every illustrated API exists in that release. No filesystem-time fallback.
"""

import argparse
import re
import subprocess
import sys
import tomllib
from datetime import UTC, date, datetime
from pathlib import Path

FIELDS = re.compile(r"^(date|updated|version):.*(?:\n|$)", re.MULTILINE)


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True,
    ).stdout


def split_page(text):
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return "", text
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            return "".join(lines[1:i]), "".join(lines[i + 1:])
    raise ValueError("Unclosed front matter")


def content(text):
    header, body = split_page(text)
    return FIELDS.sub("", header), body.lstrip("\n")


def history_dates(root, relative):
    log = git(root, "log", "--follow", "--format=%H%x09%cI", "--name-only", "--", relative)
    snapshots = []
    revision = None
    for line in log.splitlines():
        if re.fullmatch(r"[0-9a-f]{40}\t.+", line):
            revision, timestamp = line.split("\t", 1)
            day = datetime.fromisoformat(timestamp).astimezone(UTC).date().isoformat()
        elif line and revision:
            snapshots.append((day, revision, line))
            revision = None
    if not snapshots:
        raise ValueError(f"{relative}: no Git history. Commit the page before stamping.")
    # Walk past metadata-only commits so committing the stamps cannot stale them.
    previous = None
    for i, (day, revision, path) in enumerate(snapshots):
        value = content(git(root, "show", f"{revision}:{path}"))
        if previous is not None and previous != value:
            return snapshots[-1][0], snapshots[i - 1][0]
        if i == len(snapshots) - 1:
            return snapshots[-1][0], day
        previous = value


def stamped(text, published, updated, version):
    header, body = split_page(text)
    existing = re.findall(r"^date:\s*(.*?)\s*$", header, re.MULTILINE)
    if len(existing) > 1:
        raise ValueError("Duplicate date in front matter")
    if existing:
        published = existing[0].strip("\"'")
        if date.fromisoformat(published).isoformat() != published:
            raise ValueError("Publication date must use YYYY-MM-DD")
    fields = f'date: "{published}"\nupdated: "{updated}"\nversion: "{version}"\n'
    return "---\n" + FIELDS.sub("", header) + fields + "---\n" + (
        body if header else "\n" + body.lstrip("\n")
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Report stale metadata without writing files")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2],
                        help="Repository root (default: this script's repository)")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        if git(root, "rev-parse", "--is-shallow-repository").strip() == "true":
            raise ValueError("Date stamping requires full Git history (checkout fetch-depth: 0).")
        version = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"]["version"]
        pages = sorted(set((root / "docs").glob("*.md")) | set((root / "docs/blog").glob("*.md")))
        if not pages:
            raise ValueError("No blog or top-level documentation pages found")
        changes = []
        for page in pages:
            text = page.read_text(encoding="utf-8")
            relative = page.relative_to(root).as_posix()
            published, updated = history_dates(root, relative)
            replacement = stamped(text, published, updated, version)
            if text != replacement:
                changes.append((page, replacement))
        for page, replacement in changes:
            print(f"{'STALE' if args.check else 'STAMP'} {page.relative_to(root).as_posix()}")
            if not args.check:
                page.write_text(replacement, encoding="utf-8")
        print(f"Checked {len(pages)} pages; {len(changes)} {'stale' if args.check else 'stamped'}.")
        return int(args.check and bool(changes))
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
