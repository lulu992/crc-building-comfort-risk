"""Job lists of the second-revision realised-state sweeps (rev2_chained_pb.py), one line per run.

B1 bias sweep: anchor fed by the ridge estimate times s, district CRC and per-building split fallback (exact twin);
   wider gain grid for the per-building fallback at selected scales.
B2 error sweep: ARX twin with the cooling coefficients times q, ARX twin with state-estimation noise, AR(1) forecast
   noise on the estimate; district and per-building (anchor: unscaled estimate).
B4 window: per-building split fallback with 14 + 14 calibration days.
Writes <out_dir>/list_<group>_<k>.txt with at most `per` lines (M and T lines kept in separate lists).
"""
import os
import sys

SEEDS = range(10)
SCALES = (0.70, 0.75, 0.80, 0.90, 0.95, 1.05, 1.10, 1.20, 1.25, 1.30)
WIDE_MS = "0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.5,1.75,2.0"


def lines():
    out = {}
    for S in ("M", "T"):
        g = out.setdefault(f"B1{S}", [])
        for sc in SCALES:
            for mode, short in (("pb_split", "pb"), ("district", "dist")):
                for sd in SEEDS:
                    g.append(f"--setting {S} --seed {sd} --mode {mode} --anchor est --scale {sc} --alpha 0.2 "
                             f"--tag {short}_est{sc:.2f}")
        for sc in (0.70, 0.85, 1.0, 1.15, 1.30):
            for sd in SEEDS:
                g.append(f"--setting {S} --seed {sd} --mode pb_split --anchor est --scale {sc} --alpha 0.2 "
                         f"--ms {WIDE_MS} --tag pbwide_est{sc:.2f}")
        g = out.setdefault(f"B2{S}", [])
        cfgs = [(f"arxq{q:.1f}", f"--twin arx --arx_qscale {q}") for q in (0.6, 0.8, 1.0, 1.2, 1.4)]
        cfgs += [(f"arxn{t:.1f}_{s:.1f}", f"--twin arx --temp_sd {t} --soc_sd {s}")
                 for t, s in ((0.5, 0.1), (1.0, 0.1), (2.0, 0.2))]
        cfgs += [(f"fc{f:.1f}", f"--fc_sd {f}") for f in (0.1, 0.2, 0.3)]
        for name, opt in cfgs:
            for mode, short in (("pb_split", "pb"), ("district", "dist")):
                for sd in SEEDS:
                    g.append(f"--setting {S} --seed {sd} --mode {mode} --anchor est --alpha 0.2 {opt} "
                             f"--tag {short}_est_{name}")
        g = out.setdefault(f"B4{S}", [])
        for src, opt in (("ideal", "--anchor ideal"), ("est", "--anchor est"), ("est085", "--anchor est --scale 0.85"),
                         ("est115", "--anchor est --scale 1.15")):
            for a in (0.1, 0.2):
                for sd in SEEDS:
                    g.append(f"--setting {S} --seed {sd} --mode pb_split {opt} --alpha {a} --half1 14 --half2 14 "
                             f"--tag pb14_{src}")
    return out


def main():
    d = sys.argv[1]
    per = {"M": 64, "T": 24}
    os.makedirs(d, exist_ok=True)
    n = 0
    for grp, ls in lines().items():
        k = per[grp[-1]]
        for i in range(0, len(ls), k):
            with open(os.path.join(d, f"list_{grp}_{i // k:02d}.txt"), "w") as f:
                f.write("\n".join(ls[i:i + k]) + "\n")
            n += 1
        print(grp, len(ls), "runs")
    print(n, "lists")


if __name__ == "__main__":
    main()
# Added after the first submission: per-building 7 + 7 split at alpha = 0.1 (no certificate possible, n = 7), the
# comparison runs of B4 at alpha = 0.1, submitted as list_B4b_M.txt / list_B4b_T_part0*.txt with lines
#   --setting <S> --seed <n> --mode pb_split <anchor options> --alpha 0.1 --tag pb_<source>
