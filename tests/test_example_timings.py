"""Checks for example timing reports and the generated gallery."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts/docs' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


timing = load('time_examples')
gallery = load('gen_examples_gallery')


@pytest.mark.parametrize(('old', 'new', 'expected'), [
    ([1.0, 1.1, 1.2], [1.5, 1.6, 1.7], 'slower'),
    ([1.5, 1.6, 1.7], [1.0, 1.1, 1.2], 'faster'),
    ([1.0, 1.2, 1.4], [1.3, 1.5, 1.7], 'same'),
    ([1.0], [2.0], 'single run'),
])
def test_classification(old, new, expected):
    from statistics import median
    assert timing.classify({'runs': old, 'median': median(old)},
                           {'runs': new, 'median': median(new)}) == expected


def test_environment_warning(capsys):
    old = {'filesystem': 'one', 'cpu': 'A', 'python': '3.12', 'requested_runs': 3, 'items': []}
    new = dict(old, filesystem='two')
    timing.compare(old, new)
    assert 'WARNING' in capsys.readouterr().out


def test_gallery_with_and_without_report(tmp_path, monkeypatch):
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'examples').mkdir()
    (tmp_path / 'examples/demo.py').write_text('"""Demo."""\n')
    (tmp_path / 'docs/page.md').write_text('<!-- run -->\n')
    target = tmp_path / 'docs/examples.md'
    target.write_text('---\ntitle: Examples\ndate: 2026-01-01\nupdated: 2026-01-02\nversion: 1\n---\n')
    reports = tmp_path / 'reports'
    reports.mkdir()
    monkeypatch.setattr(gallery, 'root', tmp_path)
    monkeypatch.setattr(gallery.subprocess, 'check_output', lambda *a, **k: b'examples/demo.py\0docs/page.md\0')
    gallery.generate(reports)
    assert 'date: 2026-01-01' in target.read_text()
    assert 'not timed' in target.read_text()
    report = {'version': '1.10.0', 'commit': '123456789', 'dirty': True, 'cpu': 'CPU', 'os': 'OS', 'python': '3', 'items': [
        {'item': 'examples/demo.py', 'median': 1.25, 'status': 'passed'}, {'item': 'docs/page.md', 'median': 2.5, 'status': 'passed'}]}
    newer = reports / 'example-times-v1.10.0.json'
    newer.write_text(json.dumps(report))
    older = reports / 'example-times-v1.9.0.json'
    older.write_text(json.dumps(dict(report, version='1.9.0', cpu='OLD')))
    os.utime(newer, (1, 1))
    gallery.generate(reports)
    page = target.read_text()
    assert '1.25 s' in page and '2.50 s' in page and 'CPU' in page
    assert '1.10.0 (commit 1234567, with local changes)' in page and 'OLD' not in page
    assert 'updated: 2026-01-02' in page and 'version: 1' in page


def test_item_failures_and_stale_output(tmp_path):
    root = tmp_path
    (root / 'scripts/docs').mkdir(parents=True)
    runner = root / 'scripts/docs/run_snippets.py'
    runner.write_text('print("STALE page:1")\nraise SystemExit(1)\n')
    (root / 'page.md').write_text('')
    stale = timing.run_item(root, 'page.md', 'docs page', 1, {})
    assert stale['status'] == 'passed' and stale['reason'] == 'stale output'
    (root / 'missing.py').write_text('import definitely_missing_module_for_timing\n')
    missing = timing.run_item(root, 'missing.py', 'script', 1, {})
    assert missing['status'] == 'skipped' and 'definitely_missing_module_for_timing' in missing['reason']
    (root / 'broken.py').write_text('raise ValueError("bad argument")\n')
    failed = timing.run_item(root, 'broken.py', 'script', 1, {})
    assert failed['status'] == 'failed' and failed['reason'] == 'ValueError: bad argument'
    (root / 'mltreelib').mkdir()
    (root / 'mltreelib/__init__.py').write_text('')
    (root / 'core.py').write_text('import mltreelib._core\n')
    core = timing.run_item(root, 'core.py', 'script', 1, {'PYTHONPATH': str(root)})
    assert core['status'] == 'failed' and 'mltreelib._core' in core['reason']
    (root / 'file.py').write_text('open("references/sources/absent.data")\n')
    ignored = timing.run_item(root, 'file.py', 'script', 1, {})
    assert ignored['status'] == 'skipped'
    assert ignored['reason'] == 'missing untracked input: references/sources/absent.data'
    (root / 'file.py').write_text('open("not-ignored.data")\n')
    assert timing.run_item(root, 'file.py', 'script', 1, {})['status'] == 'failed'


def test_tracked_changes_ignore_untracked(tmp_path, monkeypatch):
    def git(*args):
        subprocess.run(['git', *args], cwd=tmp_path, check=True, capture_output=True)

    git('init')
    git('config', 'user.email', 'test@example.com')
    git('config', 'user.name', 'Test')
    (tmp_path / 'tracked').write_text('before')
    git('add', 'tracked')
    git('commit', '-m', 'initial')
    (tmp_path / 'untracked').write_text('new')
    monkeypatch.setattr(timing, 'ROOT', tmp_path)
    assert timing.changed_tracked() == []
    (tmp_path / 'tracked').write_text('after')
    assert timing.changed_tracked() == ['tracked']


def test_failed_core_import_writes_no_report(tmp_path, monkeypatch, capsys):
    (tmp_path / 'pyproject.toml').write_text('version = "1.0.0"\n')
    monkeypatch.setattr(timing, 'ROOT', tmp_path)
    monkeypatch.setattr(timing, 'tracked', list)
    monkeypatch.setattr(timing, 'changed_tracked', list)
    monkeypatch.setattr(timing.subprocess, 'check_output', lambda *a, **k: 'abc123\n')
    monkeypatch.setattr(timing, 'imports', lambda *a: {'mltreelib': None})
    output = tmp_path / 'report.json'
    monkeypatch.setattr(sys, 'argv', ['time_examples.py', '--output', str(output)])
    with pytest.raises(SystemExit, match='import mltreelib failed'):
        timing.main()
    assert not output.exists()
