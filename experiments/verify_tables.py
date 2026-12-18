"""Verify that every table and number macro of the Letter and its Supplementary Material is regenerated, byte for byte,
from the result summaries in this repository.

Each table script below is run into its own temporary directory; every file it writes is compared with the copy of the
manuscript's table files in tables_reference/ (the files that the LaTeX source inputs). The two layout templates of
the Letter's tables (tables_reference/TEMPLATES) contain no numbers: they place macros, and the check is that every
macro they use is defined by a regenerated macro file.

  generator                               summaries read                          writes
  make_tables_v2.py      results_rolling   ANALYSIS.json (+ results_tx_nm, results_tx, results_tx_nomonth, results_compare,
                                           results_chained, configs/tx_buildings.json)   macros.tex, tab_{fixed,rolling,...}.tex
  make_tables_rev1.py    results_rev1      ANALYSIS_R1.json, OFFLINE_R1.json, WEATHER_LOAD.json        macros_rev1.tex, tab_r1_*.tex
  make_tables_split.py   results_rev1      SPLIT_R1.json, CHAINED_SPLIT_R1.json                         macros_split.tex, tab_r1_split.tex
  make_tables_pb.py      results_rev1      PERBUILDING_R1.json, CHAINED_SPLIT_PB_R1.json                macros_pb.tex, tab_pb_el.tex, tab_r1_pb.tex
  make_tables_pb_chronos.py results_rev1   CHAINED_SPLIT_PB_CHRONOS_R1.json                             macros_pbchronos.tex, tab_r1_pb_chronos.tex
  make_tables_load.py    results_rev1      ridge/TimesFM/Chronos metrics                                tab_r1_load.tex
  make_tables_rev2_*.py  results_rev2      second-revision summaries                                    macros_r2_*.tex, tab_r2_*.tex

Every generator is called as `python <script> <results_dir> <tables_dir>`; a generator that reads one summary file
instead of a directory declares it in a module constant, e.g. VERIFY_INPUT = "results_rev2/OFFLINE_R2.json". If results_rev2/ does not exist, the
second-revision generators are reported as SKIPPED (not as passed); a missing summary inside an existing results
directory makes its generator fail.

Run:  python experiments/verify_tables.py                 # compare with tables_reference/
      python experiments/verify_tables.py --paper <dir>   # also check that every macro and \\input{tables/...} used by
                                                          # <dir>/main.tex, supplement.tex, supp_sections/*.tex resolves
      python experiments/verify_tables.py --reference <dir>
Exit status 0 only if every file passes. Needs Python >= 3.9 and numpy; no simulation and no CityLearn.
"""
import argparse
import ast
import glob
import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
GENERATORS = [("make_tables_v2.py", "results_rolling"), ("make_tables_rev1.py", "results_rev1"),
              ("make_tables_split.py", "results_rev1"), ("make_tables_pb.py", "results_rev1"),
              ("make_tables_pb_chronos.py", "results_rev1"), ("make_tables_load.py", "results_rev1"),
              ("rev3_macros.py", "results_rev3")]
REV2_DIR = "results_rev2"
# LaTeX commands that may appear in the number-free layout templates
LATEX_OK = {"toprule", "midrule", "bottomrule", "cmidrule", "multicolumn", "multirow", "rotatebox", "scriptsize",
            "footnotesize", "times", "lambda", "tau", "delta", "alpha", "quad", "qquad", "begin", "end", "textit",
            "textbf", "mathrm", "le", "ge", "pm", "hline", "small", "addlinespace", "hat"}
DEF_RE = re.compile(r"\\(?:newcommand|renewcommand|providecommand)\*?\{?\\([A-Za-z]+)\}?")
USE_RE = re.compile(r"\\([A-Za-z]+)")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def verify_input(g, default):
    """Input arguments of generator g (before the output directory): the module constant VERIFY_INPUT (a path relative
    to the repository, e.g. one summary file, or a list of such paths) if the script defines one, else the results
    directory. Returned as a list."""
    tree = ast.parse(open(os.path.join(ROOT, "experiments", g)).read())
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "VERIFY_INPUT" for t in n.targets):
            v = ast.literal_eval(n.value)
            return list(v) if isinstance(v, (list, tuple)) else [v]
    return [default]


def run_generators(tmp):
    """Returns {file name: (generator, path)}, {generator: status}."""
    gens = list(GENERATORS)
    rev2 = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "experiments", "make_tables_rev2_*.py")))
    status = {}
    if os.path.isdir(os.path.join(ROOT, REV2_DIR)):
        gens += [(g, REV2_DIR) for g in rev2]
    else:
        for g in rev2:
            status[g] = f"SKIPPED ({REV2_DIR}/ not present)"
    produced = {}
    for g, res in gens:
        out = os.path.join(tmp, g[:-3])
        os.makedirs(out)
        p = subprocess.run([sys.executable, os.path.join("experiments", g), *verify_input(g, res), out], cwd=ROOT,
                           capture_output=True, text=True)
        if p.returncode != 0:
            status[g] = "FAILED\n" + p.stderr.strip()[-2000:]
            continue
        files = sorted(os.listdir(out))
        status[g] = f"ok ({len(files)} files)"
        for f in files:
            if f in produced:
                raise RuntimeError(f"{f} written by both {produced[f][0]} and {g}")
            produced[f] = (g, os.path.join(out, f))
    return produced, status


def defined_macros(paths):
    names = set()
    for p in paths:
        names |= set(DEF_RE.findall(open(p).read()))
    return names


def strip_comments(s):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in s.splitlines())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default=os.path.join(ROOT, "tables_reference"))
    ap.add_argument("--paper", default=None, help="manuscript directory with main.tex and supplement.tex")
    ap.add_argument("--keep", default=None, help="copy the regenerated files to this directory")
    args = ap.parse_args()
    ref = os.path.abspath(args.reference)
    if not os.path.isdir(ref):
        raise FileNotFoundError(ref)
    templates = [x.strip() for x in open(os.path.join(ref, "TEMPLATES")).read().split() if x.strip()]
    print("summaries read:")
    for d in ["results_rolling", "results_tx_nm", "results_tx", "results_tx_nomonth", "results_compare",
              "results_chained", "results_rev1", REV2_DIR]:
        for p in sorted(glob.glob(os.path.join(ROOT, d, "*.json"))):
            print(f"  {sha(p)}  {os.path.relpath(p, ROOT)}")
    n_fail = 0
    with tempfile.TemporaryDirectory() as tmp:
        produced, status = run_generators(tmp)
        print("\ngenerators:")
        for g, s in status.items():
            print(f"  {g}: {s}")
            n_fail += s.startswith("FAILED")
        print("\nfiles:")
        ref_files = sorted(f for f in os.listdir(ref) if f.endswith(".tex"))
        for f in ref_files:
            if f in templates:
                continue
            if f not in produced:
                skipped = f.startswith(("tab_r2_", "macros_r2_")) and any(s.startswith("SKIPPED")
                                                                          for s in status.values())
                print(f"  {'SKIP' if skipped else 'FAIL'}  {f}  (not regenerated)")
                n_fail += not skipped
                continue
            same = open(produced[f][1], "rb").read() == open(os.path.join(ref, f), "rb").read()
            print(f"  {'PASS' if same else 'FAIL'}  {f}  ({produced[f][0]})")
            n_fail += not same
            if not same:
                a = open(os.path.join(ref, f)).read().splitlines(); b = open(produced[f][1]).read().splitlines()
                diff = [f"      ref: {x}\n      new: {y}" for x, y in zip(a, b) if x != y][:3]
                print("\n".join(diff) + (f"\n      ({len(a)} vs {len(b)} lines)" if len(a) != len(b) else ""))
        extra = sorted(set(produced) - set(ref_files))
        for f in extra:
            print(f"  NOTE  {f}  regenerated but not in the reference (not used by the manuscript)")
        macros = defined_macros([p for f, (_, p) in produced.items() if f.startswith("macros")])
        print(f"\n{len(macros)} macros defined by the regenerated macro files")
        for t in templates:
            used = set(USE_RE.findall(strip_comments(open(os.path.join(ref, t)).read())))
            bad = sorted(u for u in used if u not in macros and u not in LATEX_OK)
            digits = re.findall(r"(?<![\\{=A-Za-z(])\d+\.\d+", strip_comments(open(os.path.join(ref, t)).read()))
            ok = not bad
            print(f"  {'PASS' if ok else 'FAIL'}  template {t}: {len(used & macros)} macros resolve"
                  + (f"; undefined: {bad}" if bad else "") + (f"; literal numbers {digits}" if digits else ""))
            n_fail += not ok
        if args.paper:
            pd = os.path.abspath(args.paper)
            srcs = [os.path.join(pd, "main.tex"), os.path.join(pd, "supplement.tex")] + \
                sorted(glob.glob(os.path.join(pd, "supp_sections", "*.tex")))
            own = defined_macros(srcs)
            data_macro = re.compile(r"^(rv|res|rtwo|rr)[A-Z]")          # naming of the generated macros
            for s in srcs:
                txt = strip_comments(open(s).read())
                used = {u for u in USE_RE.findall(txt) if data_macro.match(u)}
                bad = sorted(u for u in used if u not in macros and u not in own)
                inputs = re.findall(r"\\input\{(?:tables/)?(tab_[A-Za-z0-9_]+|macros[A-Za-z0-9_]*)\}", txt)
                miss = sorted({i for i in inputs if not os.path.isfile(os.path.join(ref, i + ".tex"))})
                ok = not bad and not miss
                print(f"  {'PASS' if ok else 'FAIL'}  paper {os.path.relpath(s, pd)}: {len(used)} data macros, "
                      f"{len(inputs)} table inputs" + (f"; undefined {bad}" if bad else "")
                      + (f"; missing tables {miss}" if miss else ""))
                n_fail += not ok
        if args.keep:
            os.makedirs(args.keep, exist_ok=True)
            for f, (_, p) in produced.items():
                shutil.copy(p, os.path.join(args.keep, f))
    print("\nRESULT:", "all tables regenerate identically" if n_fail == 0 else f"{n_fail} failure(s)")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
