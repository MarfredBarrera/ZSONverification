"""Per-episode results of run_ros1.sh as TSV on stdout: python parse_ros1.py OUT_DIR

Reads OUT_DIR/epi<N>.log (upstream habitat_evaluation.py stdout, single-episode mode): result category =
`Result: ...` (check_failure category or "success"), success/SPL/soft SPL = the "Average ..." table rows (one
episode), steps = last "Step: n" line, rc/seconds = the RUN_RC trailer of run_ros1.sh. A log without a
`Result:` line (crash, timeout) gets category ERROR.
"""
import re
import sys
from pathlib import Path

COLS = "epi\tresult\tsuccess\tspl\tsoft_spl\tdist_to_goal\tsteps\trc\tseconds"


def parse(log: Path) -> str:
    t = log.read_text(errors="replace")
    pct = lambda name: (m := re.search(rf"Average {name}\s*\|\s*([\d.]+)%", t)) and float(m[1]) / 100
    result = re.findall(r"^Result: (.*)$", t, re.M)
    steps = re.findall(r"Step: (\d+)-", t)
    dist = re.search(r"Average Distance to Goal\s*\|\s*([\d.]+)", t)
    rc = re.search(r"RUN_RC=(\d+) SECONDS=(\d+)", t)
    f = lambda v: "" if v is None else str(v)
    return "\t".join([
        log.stem[3:], result[-1].strip() if result else "ERROR",
        f(pct("Success")), f(pct("SPL")), f(pct("Soft SPL")), f(dist and float(dist[1])),
        steps[-1] if steps else "", rc[1] if rc else "", rc[2] if rc else "",
    ])


if __name__ == "__main__":
    logs = sorted(Path(sys.argv[1]).glob("epi*.log"), key=lambda p: int(p.stem[3:]))
    print(COLS)
    for log in logs:
        print(parse(log))
