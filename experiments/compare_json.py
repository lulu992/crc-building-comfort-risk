"""Compare two result summaries value by value: python experiments/compare_json.py <a.json> <b.json> [--tol 1e-12]

Numbers must agree to the relative tolerance (default 1e-12: the same code on the same per-run files gives the same
floating-point result up to summation order); strings, booleans, None and the key sets must be identical. Keys whose
value records the run rather than the result (wall_seconds*, git_commit, paths of input files) are listed and ignored.
Exit status 1 on any difference.
"""
import json
import math
import sys

IGNORE = ("wall_seconds", "wall_seconds_mean", "wall_seconds_max", "git_commit", "code_commit", "inputs", "input_files")


def walk(a, b, path, tol, diffs, ignored):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORE:
                ignored.add(path + "/" + k)
                continue
            if k not in a or k not in b:
                diffs.append(f"{path}/{k}: only in {'b' if k not in a else 'a'}")
                continue
            walk(a[k], b[k], path + "/" + k, tol, diffs, ignored)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} vs {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", tol, diffs, ignored)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        if (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
            if not (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)):
                diffs.append(f"{path}: {a} vs {b}")
        elif abs(a - b) > tol * max(1.0, abs(a), abs(b)):
            diffs.append(f"{path}: {a!r} vs {b!r}")
    elif a != b:
        diffs.append(f"{path}: {a!r} vs {b!r}")


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    tol = float(sys.argv[sys.argv.index("--tol") + 1]) if "--tol" in sys.argv else 1e-12
    if "--tol" in sys.argv:
        args.remove(sys.argv[sys.argv.index("--tol") + 1])
    a, b = (json.load(open(p)) for p in args[:2])
    diffs, ignored = [], set()
    walk(a, b, "", tol, diffs, ignored)
    print(f"{args[0]} vs {args[1]}: {'IDENTICAL' if not diffs else f'{len(diffs)} differences'}"
          + (f" (ignored {len(ignored)} run-record keys)" if ignored else ""))
    for d in diffs[:20]:
        print("   ", d)
    sys.exit(1 if diffs else 0)


if __name__ == "__main__":
    main()
