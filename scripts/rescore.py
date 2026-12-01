"""Re-score every released answer and check it against the stored verdict.

For every result file, arm and case (and every rerun / repeat of an arm), recompute right / wrong / escalated
from the stored answer and the gold label with scripts/tasks.py, then compare with the stored verdict and with
the arm's stored totals. TeleLogs, ContractNLI, CTI-Bench and tau2-bench re-score from the released files alone.
MedCalc needs each case's answer limits and output type: run scripts/join_datasets.py --task medcalc first
(otherwise MedCalc is skipped and reported).

    python scripts/rescore.py
Exit 0 when every recomputed verdict equals the stored one.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tasks import verdict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    med = ROOT / "data/external/cases_medcalc.jsonl"
    medcases = {}
    if med.exists():
        medcases = {c["id"]: c for c in map(json.loads, med.read_text().splitlines())}
    c = Counter()
    for p in sorted((ROOT / "data/results").glob("*_seed*.json")):
        d = json.loads(p.read_text())
        task = d["task"]
        if task == "medcalc" and not medcases:
            c["medcalc_skipped_files"] += 1
            continue
        gold = {}
        for arm, v in d["arms"].items():
            right = wrong = 0
            for r in v["results"]:
                q = medcases[r["id"]] if task == "medcalc" else {"gold": r["gold"]}
                gold[r["id"]] = q
                got = None if r.get("stop") == "api_error" else verdict(task, r["answer"], q)
                c["rows"] += 1
                if got != r["verdict"]:
                    c["row_mismatch"] += 1
                    print(f"MISMATCH {p.stem} {arm} {r['id']}: answer={r['answer']!r} stored={r['verdict']} got={got}")
                right += got is True
                wrong += got is False
            t = v["test"]
            if (right, wrong, len(v["results"]) - right - wrong) != (t["right"], t["wrong"], t["escalated"]):
                c["total_mismatch"] += 1
                print(f"TOTALS {p.stem} {arm}: recomputed {right}/{wrong} vs stored {t['right']}/{t['wrong']}")
        extra = [(f"{a} rerun", x) for a, v in d["arms"].items() for x in v.get("test_reruns", [])]
        extra += [(f"{a} repeat", x) for a, xs in d.get("repeats", {}).items() for x in xs]
        for name, x in extra:
            for i, ans in x["answers"].items():
                got = verdict(task, ans, gold[i]) if ans or task != "tau2" else None
                c["rerun_rows"] += 1
                if got != x["verdicts"][i]:
                    c["rerun_mismatch"] += 1
                    print(f"MISMATCH {p.stem} {name} {i}: answer={ans!r} stored={x['verdicts'][i]} got={got}")
    print(dict(c))
    return 1 if c["row_mismatch"] or c["total_mismatch"] or c["rerun_mismatch"] else 0


if __name__ == "__main__":
    sys.exit(main())
