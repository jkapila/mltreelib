"""Time tracked examples and runnable documentation in an isolated working copy."""

import argparse
import ast
import datetime
import getpass
import json
import os
import platform
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = 3
SLOW_SECONDS = 60
TIMEOUT = 300


def tracked():
    return subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')[:-1]


def changed_tracked():
    output = subprocess.check_output(['git', 'diff', 'HEAD', '--name-only', '-z', '--no-renames'], cwd=ROOT)
    return sorted(os.fsdecode(path) for path in output.split(b'\0') if path)


def usage_args(path, rel):
    doc = ast.get_docstring(ast.parse(path.read_text(encoding='utf-8'))) or ''
    line = next((line.strip() for line in doc.splitlines() if line.strip().startswith('uv run')), '')
    parts = shlex.split(line)
    return parts[parts.index(rel) + 1:] if rel in parts else []


def filesystem(path):
    # Linux mount information reports filesystem type even for bind mounts.
    try:
        target = os.path.abspath(path)
        mounts = []
        for line in Path('/proc/mounts').read_text().splitlines():
            fields = line.split()
            mount = fields[1].replace('\\040', ' ')
            if target == mount or target.startswith(mount.rstrip('/') + '/'):
                mounts.append((len(mount), fields[2]))
        return max(mounts)[1] if mounts else 'unknown'
    except OSError:
        return 'unknown'


def cpu_model():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.lower().startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or 'unknown'


def classify(old, new):
    if len(old['runs']) < 2 or len(new['runs']) < 2:
        return 'single run'
    a, b = old['median'], new['median']
    if abs(b - a) <= 0.2 or abs(b - a) <= 0.1 * a:
        return 'same'
    if max(old['runs']) >= min(new['runs']) and max(new['runs']) >= min(old['runs']):
        return 'same'
    return 'slower' if b > a else 'faster'


def compare(old, new):
    keys = ('filesystem', 'cpu', 'cpu_count', 'python', 'requested_runs')
    mismatch = [key for key in keys if old.get(key) != new.get(key) or old.get(key) is None]
    if mismatch:
        print('WARNING: environment differs or is unknown: ' + ', '.join(mismatch))
    before = {row['item']: row for row in old['items']}
    print('| Item | Old (s) | New (s) | Change (s) | Change (%) | Result |')
    print('| --- | ---: | ---: | ---: | ---: | --- |')
    for row in new['items']:
        prev = before.get(row['item'])
        if (not prev or prev['status'] != 'passed' or row['status'] != 'passed'
                or prev['median'] is None or row['median'] is None):
            continue
        a, b = prev['median'], row['median']
        pct = f'{(b - a) / a * 100:+.1f}%' if a else 'n/a'
        print(f"| {row['item']} | {a:.2f} | {b:.2f} | {b-a:+.2f} | {pct} | {classify(prev, row)} |")


def imports(env, cwd):
    result = {}
    for name in ('mltreelib', 'pandas', 'matplotlib'):
        start = time.perf_counter()
        try:
            proc = subprocess.run([sys.executable, '-c', f'import {name}'], cwd=cwd, env=env,
                                  capture_output=True, text=True, timeout=TIMEOUT, check=False)
            result[name] = time.perf_counter() - start if proc.returncode == 0 else None
        except subprocess.TimeoutExpired:
            result[name] = None
        print(f"import {name}: {result[name]:.2f} s" if result[name] is not None else f'import {name}: unavailable')
    return result


def run_item(root, item, kind, count, env):
    path = root / item
    command = ([sys.executable, str(path), *usage_args(path, item)] if kind == 'script' else
               [sys.executable, str(root / 'scripts/docs/run_snippets.py'), '--check', str(path)])
    row = {'item': item, 'kind': kind, 'status': 'passed', 'runs': [], 'median': None, 'reason': ''}
    for _ in range(count):
        start = time.perf_counter()
        try:
            proc = subprocess.run(command, cwd=root, env=env, capture_output=True, text=True, timeout=TIMEOUT, check=False)
        except subprocess.TimeoutExpired:
            row.update(status='failed', reason=f'timeout after {TIMEOUT} s')
            break
        elapsed = time.perf_counter() - start
        output = proc.stdout + '\n' + proc.stderr
        missing = re.search(r"ModuleNotFoundError: No module named ['\"]([^'\"]+)", output)
        if missing and missing.group(1).split('.')[0] != 'mltreelib':
            row.update(status='skipped', reason=f'missing module: {missing.group(1)}')
            break
        stale = kind == 'docs page' and proc.returncode == 1 and 'STALE ' in output and 'FAIL ' not in output
        if proc.returncode and not stale:
            lines = output.strip().splitlines()
            reason = lines[-1] if lines else f'exit {proc.returncode}'
            file_error = re.search(r"FileNotFoundError: \[Errno 2\] No such file or directory: (.+)$", reason)
            if file_error:
                try:
                    missing_path = (root / ast.literal_eval(file_error.group(1))).resolve().relative_to(root.resolve())
                    ignored = subprocess.run(['git', 'check-ignore', '-q', '--', str(missing_path)],
                                             cwd=ROOT, check=False).returncode == 0
                    if ignored:
                        row.update(status='skipped', reason=f'missing untracked input: {missing_path.as_posix()}')
                        break
                except (ValueError, SyntaxError):
                    pass
            for secret in (str(root), str(ROOT), str(Path.home()), getpass.getuser(), platform.node()):
                if not secret:
                    continue
                reason = reason.replace(secret, '<path>')
            row.update(status='failed', reason=reason)
            break
        if stale:
            row['reason'] = 'stale output'
        row['runs'].append(elapsed)
        if elapsed > SLOW_SECONDS:
            break
    if row['runs']:
        row['median'] = statistics.median(row['runs'])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='*')
    parser.add_argument('--runs', type=int, default=DEFAULT_RUNS)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be positive')
    files = tracked()
    candidates = [(p, 'script') for p in files if p.startswith('examples/') and p.endswith('.py')]
    candidates += [(p, 'docs page') for p in files if p.startswith('docs/') and p.endswith('.md')
                   and '<!-- run -->' in (ROOT / p).read_text(encoding='utf-8')]
    if args.paths:
        selected = {Path(p).as_posix() for p in args.paths}
        unknown = selected - {p for p, _ in candidates}
        if unknown:
            parser.error('unknown items: ' + ', '.join(sorted(unknown)))
        candidates = [(p, k) for p, k in candidates if p in selected]
    version = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / 'pyproject.toml').read_text(), re.MULTILINE).group(1)
    changed_paths = changed_tracked()
    interpreter = Path(sys.executable).resolve()
    fs = {'working_copy': filesystem(ROOT), 'interpreter': filesystem(interpreter),
          'environment': filesystem(sys.executable),
          'same': os.stat(ROOT).st_dev == os.stat(interpreter).st_dev}
    result = {'version': version, 'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  'dirty': bool(changed_paths), 'changed_paths': changed_paths, 'date': datetime.date.today().isoformat(), 'cpu': cpu_model(), 'cpu_count': os.cpu_count(),
                  'os': platform.system() + ' ' + platform.release(), 'python': platform.python_version(), 'filesystem': fs,
                  'requested_runs': args.runs, 'items': []}
    with tempfile.TemporaryDirectory(prefix='mltreelib-examples-') as temp:
        root = Path(temp) / 'tree'
        for name in files:
            source = ROOT / name
            if source.is_file():
                dest = root / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest)
        # Copy local datasets as inputs; examples can write only to the copy.
        if (ROOT / 'datasets').is_dir():
            shutil.copytree(ROOT / 'datasets', root / 'datasets', dirs_exist_ok=True, symlinks=False)
        # Copy the active extension so editable installs do not import from the real tree.
        for source in (ROOT / 'python/mltreelib').glob('_core*.so'):
            if sys.implementation.cache_tag in source.name:
                shutil.copy2(source, root / 'python/mltreelib' / source.name)
        fs['execution_copy'] = filesystem(root)
        env = dict(os.environ, MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1',
                   PYTHONPATH=str(root / 'python'), HOME=temp, XDG_CACHE_HOME=str(Path(temp) / 'cache'))
        result['import_seconds'] = imports(env, root)
        if result['import_seconds']['mltreelib'] is None:
            raise SystemExit('error: import mltreelib failed in the isolated copy; no report written')
        for item, kind in candidates:
            row = run_item(root, item, kind, args.runs, env)
            result['items'].append(row)
            print(f"{item}: {row['status']} {row['median'] if row['median'] is not None else row['reason']}", flush=True)
    output = args.output or ROOT / 'benchmarks/results' / f'example-times-v{version}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    if args.compare:
        compare(json.loads(args.compare.read_text(encoding='utf-8')), result)
    return 0


if __name__ == '__main__':
    sys.exit(main())
