"""Check that rev2_chained_pb.py reproduces a first-revision realised-state file exactly.

  python experiments/rev2_check_repro.py <rev2 file> <rev1 file>

Compares the deployed member of every building and day, the per-building daily records (occupied hours, violations,
cost, reference cost) and, for pb_split, m_hat / selected / certified of every week. Exits non-zero on any difference.
rev1 district files (rev1_chained.py) store the selected member index per day; rev1 pb files store names per building.
"""
import json
import sys


def main():
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    ra = a["run"]
    rb = b["runs"][str(float(a["config"]["alpha"]))] if "runs" in b else b["run"]
    diffs = []
    if ra["daily"] != rb["daily"]:
        diffs.append("daily records")
    dm_b = rb["day_member"]
    if dm_b and not isinstance(dm_b[0], dict):                      # rev1_chained: member index for all buildings
        names = ra["buildings"]
        dm_b = [{n: f"lam{k}" for n in names} for k in dm_b]
    if ra["day_member"] != dm_b:
        diffs.append("day_member")
    if ra["mode"] == "pb_split":
        for wa, wb in zip(ra["weeks"], rb["weeks"]):
            for k in ("m_hat", "selected", "certified"):
                if wa[k] != wb[k]:
                    diffs.append(f"week {wa['start']} {k}")
    else:
        for wa, wb in zip(ra["weeks"], rb["weeks"]):
            for k in ("selected", "certified"):
                if wa[k] != wb[k]:
                    diffs.append(f"week {wa['start']} {k}")
    if len(ra["weeks"]) != len(rb["weeks"]):
        diffs.append("number of weeks")
    print(json.dumps({"rev2": sys.argv[1], "rev1": sys.argv[2], "differences": diffs}))
    if diffs:
        sys.exit(1)


if __name__ == "__main__":
    main()
