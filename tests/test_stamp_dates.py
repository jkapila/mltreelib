"""Exercise date stamping through its CLI against isolated Git history."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/docs/stamp_dates.py"


def git(root, *args, date=None):
    env = os.environ.copy()
    if date:
        env.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True,
        text=True, env=env,
    ).stdout


def commit(root, date):
    git(root, "add", ".")
    git(root, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "-c", "core.hooksPath=/dev/null", "commit", "-qm", "test", date=date)


def run(root, *args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--root", str(root), *args],
        check=False, text=True, capture_output=True,
    )


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "Cargo.toml").write_text('[workspace.package]\nversion = "0.4.16"\n')
    (tmp_path / "docs/blog").mkdir(parents=True)
    (tmp_path / "docs/index.md").write_text("# Home\n")
    (tmp_path / "docs/blog/post.md").write_text('---\ntitle: "Keep me"\n---\n\n# Body\n')
    commit(tmp_path, "2026-01-02T23:00:00-02:00")
    return tmp_path


def test_stamp_check_and_metadata_only_commit_are_idempotent(repo):
    page = repo / "docs/blog/post.md"
    result = run(repo, "--check")
    assert result.returncode == 1
    assert "STALE docs/blog/post.md" in result.stdout
    assert "date:" not in page.read_text()
    result = run(repo)
    assert result.returncode == 0, result.stderr
    stamped = page.read_text()
    assert 'date: "2026-01-03"' in stamped
    assert 'updated: "2026-01-03"' in stamped
    assert 'version: "0.4.16"' in stamped
    assert 'title: "Keep me"' in stamped
    assert stamped.endswith("\n# Body\n")
    assert 'date: "2026-01-03"' in (repo / "docs/index.md").read_text()
    commit(repo, "2026-02-01T12:00:00Z")
    result = run(repo, "--check")
    assert result.returncode == 0, result.stdout + result.stderr
    assert page.read_text() == stamped


def test_content_change_updates_date_but_preserves_publication_and_version(repo):
    page = repo / "docs/blog/post.md"
    page.write_text('---\ndate: "2025-12-01"\n---\n\n# New body\n')
    commit(repo, "2026-02-04T12:00:00Z")
    assert run(repo).returncode == 0
    assert 'date: "2025-12-01"' in page.read_text()
    assert 'updated: "2026-02-04"' in page.read_text()
    (repo / "Cargo.toml").write_text('[workspace.package]\nversion = "0.4.17"\n')
    assert run(repo, "--check").returncode == 1
    assert run(repo).returncode == 0
    assert 'version: "0.4.17"' in page.read_text()


def test_untracked_page_fails_without_partial_writes(repo):
    before = (repo / "docs/index.md").read_bytes()
    (repo / "docs/blog/new.md").write_text("# New\n")
    result = run(repo)
    assert result.returncode == 2
    assert "Git history" in result.stderr
    assert (repo / "docs/index.md").read_bytes() == before


def test_shallow_history_is_rejected(repo, tmp_path):
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", "--depth=1", repo.as_uri(), str(clone))
    result = run(clone, "--check")
    assert result.returncode == 2
    assert "full Git history" in result.stderr


def test_malformed_front_matter_is_not_overwritten(repo):
    page = repo / "docs/blog/post.md"
    page.write_text("---\ntitle: broken\n# Body\n")
    before = page.read_bytes()
    result = run(repo)
    assert result.returncode == 2
    assert "front matter" in result.stderr
    assert page.read_bytes() == before


def test_rename_preserves_first_record_and_content_date(repo):
    git(repo, "mv", "docs/blog/post.md", "docs/blog/renamed.md")
    commit(repo, "2026-03-01T12:00:00Z")
    result = run(repo)
    assert result.returncode == 0, result.stderr
    text = (repo / "docs/blog/renamed.md").read_text()
    assert 'date: "2026-01-03"' in text
    # A move alone does not change the article content.
    assert 'updated: "2026-01-03"' in text


def test_invalid_publication_date_rejects_without_partial_writes(repo):
    page = repo / "docs/blog/post.md"
    page.write_text('---\ndate: "2024-02-30"\n---\n\n# Body\n')
    before = {path: path.read_bytes() for path in (repo / "docs").rglob("*.md")}
    result = run(repo)
    assert result.returncode == 2
    assert result.stderr.startswith("ERROR:")
    assert {path: path.read_bytes() for path in before} == before


def test_multiple_metadata_commits_keep_latest_content_date(repo):
    page = repo / "docs/blog/post.md"
    assert run(repo).returncode == 0
    commit(repo, "2026-02-01T12:00:00Z")
    page.write_text(page.read_text().replace("# Body", "# Changed"))
    commit(repo, "2026-03-02T23:30:00-03:00")
    assert run(repo).returncode == 0
    commit(repo, "2026-04-01T12:00:00Z")
    page.write_text(page.read_text().replace('version: "0.4.16"', 'version: "0.0.0"'))
    commit(repo, "2026-05-01T12:00:00Z")
    assert run(repo).returncode == 0
    commit(repo, "2026-06-01T12:00:00Z")
    assert run(repo, "--check").returncode == 0
    assert 'updated: "2026-03-03"' in page.read_text()
