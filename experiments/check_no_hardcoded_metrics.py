#!/usr/bin/env python3
import ast
import os

ROOT = os.path.dirname(os.path.abspath(__file__))

RANGE_CANDIDATES = [
    (0.5, 1.0),
    (30.0, 60.0),
    (40.0, 100.0),
]


def _is_metric_literal(value):
    if not isinstance(value, (int, float)):
        return False
    numeric = float(value)
    return any(lo <= numeric <= hi for lo, hi in RANGE_CANDIDATES)


def _iter_direct_metric_literals(node):
    if isinstance(node, ast.Return):
        value = node.value
        if isinstance(value, ast.Constant) and _is_metric_literal(value.value):
            yield value.lineno, float(value.value), "return"
        return

    if isinstance(node, ast.Dict):
        for key, value in zip(node.keys, node.values):
            if isinstance(value, ast.Constant) and _is_metric_literal(value.value):
                yield value.lineno, float(value.value), "dict"


def check_file(path):
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read()
    try:
        tree = ast.parse(text, filename=path)
    except SyntaxError as exc:
        raise SystemExit(f"Syntax error in {path}: {exc}")

    offenders = []
    for node in ast.walk(tree):
        for lineno, literal, context in _iter_direct_metric_literals(node):
            offenders.append((lineno, literal, context))
    return offenders


def main():
    offenders = []
    for entry in sorted(os.listdir(ROOT)):
        if not entry.endswith(".py"):
            continue
        if entry in {"check_no_hardcoded_metrics.py", "metrics.py", "run_experiments.py"}:
            continue
        path = os.path.join(ROOT, entry)
        found = check_file(path)
        if found:
            offenders.extend((path, item) for item in found)

    if offenders:
        print("Hardcoded metric-like literals found:")
        for path, (lineno, literal, context) in offenders:
            print(f"- {path}:{lineno}: {context} literal {literal}")
        return 1
    print("No hardcoded metric-like literals found in experiments/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
