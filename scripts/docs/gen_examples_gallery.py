"""Generate the examples gallery from tracked scripts and the latest timing report."""

import ast
import json
import re
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[2]
BLOB = 'https://github.com/jkapila/mltreelib/blob/main/'


def generate(results_dir=None):
    files = subprocess.check_output(['git', 'ls-files', '-z', 'examples', 'docs'], cwd=root).decode().split('\0')
    reports = [(tuple(map(int, match.groups())), path)
               for path in (results_dir or root / 'benchmarks/results').glob('example-times-v*.json')
               if (match := re.fullmatch(r'example-times-v(\d+)\.(\d+)\.(\d+)\.json', path.name))]
    report = json.loads(max(reports, key=lambda pair: pair[0])[1].read_text(encoding='utf-8')) if reports else None
    timings = {row['item']: row for row in report['items']} if report else {}

    def timing(rel):
        row = timings.get(rel, {})
        value = row.get('median') if row.get('status') == 'passed' else None
        return f'{value:.2f} s' if value is not None else 'not timed'

    rows = []
    for rel in sorted(p for p in files if p.startswith('examples/') and p.endswith('.py')):
        f = root / rel
        doc = ast.get_docstring(ast.parse(f.read_text(encoding='utf-8'))) or ''
        first = doc.strip().split('\n')[0].strip().rstrip('.') if doc else ''
        cmd = next((line.strip() for line in doc.splitlines() if line.strip().startswith('uv run')), f'uv run python {rel}')
        rows.append(f"| [`{f.name}`]({BLOB}{rel}) | {first.replace('|', '/') or '-'} | `{cmd}` | {timing(rel)} |")
    pages = sorted(p for p in files if p.startswith('docs/') and p.endswith('.md')
                   and '<!-- run -->' in (root / p).read_text(encoding='utf-8'))
    page_rows = [f'| [{p[5:]}]({p[5:]}) | {timing(p)} |' for p in pages]
    output = root / 'docs/examples.md'
    existing = output.read_text(encoding='utf-8')
    front = existing.split('---', 2)[1] if existing.startswith('---\n') else '\ntitle: Examples\n'
    machine = (f"Timings use mltreelib {report['version']} (commit {report['commit'][:7]}"
               f"{', with local changes' if report.get('dirty') else ''}) on {report['cpu']} ({report['os']}, Python {report['python']})."
               if report else 'Timings are not available yet.')
    page = f'''---{front}---

# Examples

Short, runnable scripts. Each one finishes quickly and prints what to look for. For explanation, use the [Guides](guides/index.md) (do a task) or the [Concepts](concepts/core-tree-architecture.md) (how it works).

Run any script from the repository root:

```bash
uv run python examples/quickstart.py
```

{machine}

| Script | What it shows | Run | Time |
| :--- | :--- | :--- | ---: |
{chr(10).join(rows)}

## Runnable documentation

| Page | Time |
| :--- | ---: |
{chr(10).join(page_rows)}
'''
    output.write_text(page, encoding='utf-8')
    print(f'wrote docs/examples.md ({len(rows)} scripts)')


if __name__ == '__main__':
    generate()
