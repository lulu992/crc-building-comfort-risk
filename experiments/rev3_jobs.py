"""Write the job lists of the third-round runs (one shell command per line) for a local parallel queue (xargs -P).

train.txt  every training run, longest first (T labels before M; 75-episode budget check first)
cf.txt     every counterfactual rollout job (needs the models and the label's anchor job)
A job whose output file exists is skipped by its own command, so the lists can be re-run after an interruption.

Run: python experiments/rev3_jobs.py <out_dir>    (paths below are those of the machine used for the runs)
"""
import os
import sys

PY = "~/envs/hcsg/bin/python"
CODE = "~/hcsg/code"
R = "~/hcsg/rev3"
SEEDS = range(10)
EQ = ["eqgrid", "eqcost", "eqlagr0.05", "eqlagr0.10", "eqlagr0.20", "eqlagr0.30"]
ENV = "export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CODE_COMMIT=$(cat ~/hcsg/CODE_COMMIT)"


def train(label, seed, kind, ep=25, tag=""):
    m = f"{R}/models/{label}_seed{seed}_{kind}{tag}.json"
    log = f"{R}/logs/train_{label}_seed{seed}_{kind}{tag}.log"
    return (f"{ENV}; cd {CODE}; [ -f {m} ] || {PY} experiments/rev3_train.py --label {label} --seed {seed} "
            f"--kind {kind} --train_episodes {ep} --tag '{tag}' --model_dir {R}/models > {log} 2>&1")


def cf(label, seed, fam, tag=""):
    o = f"{R}/cf/cf3_{label}_seed{seed}_{fam}{tag}.json"
    log = f"{R}/logs/cf_{label}_seed{seed}_{fam}{tag}.log"
    return (f"{ENV}; cd {CODE}; [ -f {o} ] || {PY} experiments/rev3_counterfactual.py --label {label} --seed {seed} "
            f"--family {fam} --kind_tag '{tag}' --model_dir {R}/models --output_dir {R}/cf > {log} 2>&1")


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    tr, cfj = [], []
    for lab in ("T1", "M"):                                   # training-budget check
        for s in range(3):
            tr.append(train(lab, s, "eqcost", 75, "_ep75"))
            cfj.append(cf(lab, s, "eqcost", "_ep75"))
    for lab in ("T1", "T2", "T3", "T4", "T5", "M"):
        kinds = ["grid"] + EQ if lab in ("T1", "M") else ["grid", "eqcost"]
        for s in SEEDS:
            for k in kinds:
                tr.append(train(lab, s, k))
        fams = ["grid", "eqgrid", "eqcost", "eqlagr"] if lab in ("T1", "M") else ["grid", "eqcost"]
        for s in SEEDS:
            for f in fams:
                cfj.append(cf(lab, s, f))
    anchors = [cf(lab, 0, "anchor") for lab in ("M", "T1", "T2", "T3", "T4", "T5")]
    open(os.path.join(out, "train.txt"), "w").write("\n".join(anchors + tr) + "\n")
    open(os.path.join(out, "cf.txt"), "w").write("\n".join(cfj) + "\n")
    print(len(anchors), "anchor jobs,", len(tr), "training jobs,", len(cfj), "rollout jobs")


if __name__ == "__main__":
    main()
