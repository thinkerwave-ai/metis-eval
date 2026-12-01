"""Post-hoc robustness analyses for the Metis paper (draft 5), from the released per-case results.

Every analysis here was defined AFTER the results were seen (in response to an internal review of
draft 4). None of them is a pre-specified test. No model calls:
reads data/results/*_seed*.json and data/spend_ledger.jsonl only.

Analyses
  1. Escalation-cost sweep (headline settings): net_c = right - wrong - c * escalated, c in {0, 0.25, 0.5},
     for every arm, the trivial policies, and the cascades; paired Δ(T run k - Opus 5.5) with a split-stratified
     bootstrap CI at each c.
  2. Trivial baselines per setting: always-escalate (net 0 at c = 0) and the best constant answer (one label
     for every case; chosen with knowledge of the test labels, so an upper bound for a majority-class rule).
  3. Cascade: the cheap worker with Metis answers; each case it escalates is sent to Opus 5.5 (with A's
     instruction, the per-case answer already in the files). Cost = T's cost + Opus's cost on those cases.
     A control cascade does the same with the unchanged instruction A.
  4. What escalated cases look like: Opus's and A's accuracy on the cases T escalated.
  5. Run-vs-run paired comparisons of the three optimisation runs (optimiser variance on the primary endpoint).
  6. Net as a second endpoint: paired sign-flip randomisation test on per-case score differences (T - A),
     Holm over the 16 single-turn settings.
  7. Sensitivity without the 1 Dec answer-recovery rule (recovered answers scored as escalations again).
  8. Mean input / output tokens per case for the headline arms (output = billed output tokens).
  9. Approximate optimisation cost per split for the headline settings and the break-even case count vs Opus.
 10. Development-contamination sensitivity (added at the draft-5 final check): the TeleLogs Haiku headline
     comparisons restricted to test cases never used (as train or test case) in any 26 Nov 2026 development run
     (case ids in data/dev_case_ids_rca.json), per optimisation run and for the mean of the three runs.

Outputs: outputs/POSTHOC.md, outputs/posthoc_numbers.json and the LaTeX tables
outputs/latex/posthoc_sweep.tex, posthoc_appendix.tex and posthoc_contamination.tex (\\input by the paper).

Run: python scripts/paper_posthoc.py   (needs numpy)
"""
from __future__ import annotations

import collections
import json
import os
import re
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "data/results"
LEDGER = ROOT / "data/spend_ledger.jsonl"
OUT_MD = ROOT / "outputs/POSTHOC.md"
OUT_JSON = ROOT / "outputs/posthoc_numbers.json"
OUT_TEX = ROOT / "outputs/latex/posthoc_sweep.tex"          # Table tab:sweep (main text)
OUT_TEX_APP = ROOT / "outputs/latex/posthoc_appendix.tex"   # Table tab:trivial (appendix)
OUT_TEX_DEV = ROOT / "outputs/latex/posthoc_contamination.tex"   # Table tab:devclean (appendix)
DEV_IDS = ROOT / "data/dev_case_ids_rca.json"   # case ids of the 26 Nov 2026 development runs
LEAKAGE = ROOT / "data/leakage_scan.json"   # precomputed (needs withheld instructions and case inputs)
SEEDS = (7, 11, 23)
COSTS = (0.0, 0.25, 0.5)
DRAWS = 10000

SINGLE = [("rca", "haiku", "TeleLogs / Haiku 5.5"), ("rca", "gpt41mini-free", "TeleLogs / GPT-4.1-mini"),
          ("rca", "qwen3-free", "TeleLogs / Qwen3"), ("rca", "deepseek-free", "TeleLogs / DeepSeek"),
          ("cnli", "haiku-free", "ContractNLI / Haiku 5.5"), ("cnli", "gpt41mini-free", "ContractNLI / GPT-4.1-mini"),
          ("cnli", "qwen3-free", "ContractNLI / Qwen3"), ("cnli", "deepseek-free", "ContractNLI / DeepSeek"),
          ("medcalc", "haiku-free", "MedCalc / Haiku 5.5"), ("medcalc", "gpt41mini-free", "MedCalc / GPT-4.1-mini"),
          ("medcalc", "qwen3-free", "MedCalc / Qwen3"),
          ("vuln", "haiku-free", "CTI-Bench / Haiku 5.5"), ("vuln", "gpt41mini-free", "CTI-Bench / GPT-4.1-mini"),
          ("vuln", "qwen3-free", "CTI-Bench / Qwen3"), ("vuln", "deepseek-free", "CTI-Bench / DeepSeek"),
          ("vuln", "kimi-free", "CTI-Bench / Kimi K2")]
HEADLINE = [("rca", "haiku", ["haiku", "haiku-rep2", "haiku-rep3"], "TeleLogs, Claude Haiku 5.5"),
            ("cnli", "qwen3-free", ["qwen3-free", "qwen3-free-rep2", "qwen3-free-rep3"], "ContractNLI, Qwen3-235B")]

_cache: dict = {}


def f(task: str, worker: str, seed: int) -> dict | None:
    p = RES / f"{task}_{worker}_seed{seed}.json"
    if p not in _cache:
        _cache[p] = json.loads(p.read_text()) if p.exists() else None
    return _cache[p]


def arm(task, worker, seed, a) -> list[dict] | None:
    d = f(task, worker, seed)
    return d["arms"][a]["results"] if d and a in d["arms"] else None


def sc(v, c: float = 0.0) -> float:
    return 1.0 if v is True else (-1.0 if v is False else -c)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def boot(per_split: list[np.ndarray], seed: int = 0) -> tuple[float, float]:
    """Split-stratified paired percentile bootstrap of the pooled sum (same scheme as paper_tables.py)."""
    rng = np.random.default_rng(seed)
    tot = np.zeros(DRAWS)
    for a in per_split:
        if len(a):
            tot += a[rng.integers(0, len(a), size=(DRAWS, len(a)))].sum(axis=1)
    tot.sort()
    return float(tot[int(0.025 * DRAWS)]), float(tot[int(0.975 * DRAWS)])


def signflip(per_split: list[np.ndarray], seed: int = 0, draws: int = 200000) -> float:
    """Two-sided paired sign-flip randomisation test of the pooled sum of per-case differences."""
    d = np.concatenate(per_split) if per_split else np.zeros(0)
    d = d[d != 0]
    if not len(d):
        return 1.0
    obs = abs(d.sum())
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(draws // 20000):
        s = rng.integers(0, 2, size=(20000, len(d))) * 2 - 1
        hits += int((np.abs((s * d).sum(axis=1)) >= obs - 1e-9).sum())
    return (hits + 1) / (draws + 1)


def tot(rows: list[dict], c: float = 0.0) -> dict:
    r = sum(x["verdict"] is True for x in rows)
    w = sum(x["verdict"] is False for x in rows)
    e = len(rows) - r - w
    return {"right": r, "wrong": w, "esc": e, "n": len(rows), "net": r - w, "net_c": r - w - c * e,
            "usd": sum(x.get("usd", 0.0) or 0.0 for x in rows),
            "in": sum(x.get("in", 0) or 0 for x in rows), "out": sum(x.get("out", 0) or 0 for x in rows)}


def paired(pairs: list[tuple[list[dict], list[dict]]], c: float = 0.0) -> dict:
    """pairs = [(X rows, B rows) per split]; Δ = X - B on the score with escalation cost c."""
    per, xw, bw = [], 0, 0
    for X, Bs in pairs:
        Xd, Bd = {r["id"]: r["verdict"] for r in X}, {r["id"]: r["verdict"] for r in Bs}
        ids = [i for i in Bd if i in Xd]
        per.append(np.array([sc(Xd[i], c) - sc(Bd[i], c) for i in ids]))
        xw += sum(Xd[i] is False and Bd[i] is not False for i in ids)
        bw += sum(Bd[i] is False and Xd[i] is not False for i in ids)
    lo, hi = boot(per)
    return {"d": float(sum(a.sum() for a in per)), "lo": lo, "hi": hi, "xw": xw, "bw": bw, "pw": mcnemar(xw, bw),
            "per": per}


# ------------------------------------------------------------------------------------------- policies
def cascade_rows(task, cheap_worker, cheap_arm, seed, big_arm="F_opus55", base_worker=None) -> list[dict]:
    """Cheap agent answers; cases it escalates go to the big model (answer taken from the big arm's file)."""
    cheap = arm(task, cheap_worker, seed, cheap_arm)
    big = {r["id"]: r for r in arm(task, base_worker or cheap_worker, seed, big_arm)}
    out = []
    for r in cheap:
        if r["verdict"] is None:
            b = big[r["id"]]
            out.append({"id": r["id"], "verdict": b["verdict"], "usd": (r.get("usd") or 0) + (b.get("usd") or 0),
                        "in": (r.get("in") or 0) + (b.get("in") or 0), "out": (r.get("out") or 0) + (b.get("out") or 0),
                        "routed": True})
        else:
            out.append({**r, "routed": False})
    return out


def escalate_all(rows: list[dict]) -> list[dict]:
    return [{"id": r["id"], "verdict": None, "usd": 0.0} for r in rows]


def best_constant(task: str) -> tuple[str, dict[int, list[dict]]]:
    """One constant label for every test case, the label that is most frequent among the pooled test golds
    (an upper bound for any majority-class rule). Uses the gpt41mini-free files (same test ids for every worker)."""
    rows = {s: arm(task, "gpt41mini-free", s, "A") for s in SEEDS}
    golds = collections.Counter(str(r["gold"]) for s in SEEDS for r in rows[s])
    label = golds.most_common(1)[0][0]
    return label, {s: [{"id": r["id"], "verdict": str(r["gold"]) == label, "usd": 0.0} for r in rows[s]] for s in SEEDS}


# ------------------------------------------------------------------------------------------- analyses
def headline_arms(task, base, reps):
    arms = [("A (unchanged)", base, "A"), ("AE (author-written)", base, "AE")]
    arms += [(f"T run {k + 1}", w, "T") for k, w in enumerate(reps)]
    arms += [("Claude Opus 5.5", base, "F_opus55"), ("Claude Fable 5.2", base, "F_fable52"), ("GPT-5", base, "F")]
    return arms


def sweep_and_cascade() -> tuple[dict, list[str]]:
    js, md = {}, []
    for task, base, reps, label in HEADLINE:
        rows_by_name: dict[str, dict[int, list[dict]]] = {}
        for name, w, a in headline_arms(task, base, reps):
            rows_by_name[name] = {s: arm(task, w, s, a) for s in SEEDS}
        rows_by_name["Always escalate"] = {s: escalate_all(arm(task, base, s, "A")) for s in SEEDS}
        lab, const = best_constant(task)
        rows_by_name[f"Constant answer ({lab})"] = const
        for k, w in enumerate(reps):
            rows_by_name[f"Cascade: T run {k + 1} → Opus"] = {s: cascade_rows(task, w, "T", s, base_worker=base) for s in SEEDS}
        rows_by_name["Cascade: A → Opus (control)"] = {s: cascade_rows(task, base, "A", s) for s in SEEDS}
        opus = rows_by_name["Claude Opus 5.5"]
        t1usd = sum(tot(rows_by_name["T run 1"][s])["usd"] for s in SEEDS)
        sj = {}
        md += [f"\n## Escalation-cost sweep and cascade: {label} (360 case-runs, POST HOC)\n",
               "net_c = right − wrong − c·escalated. Δ vs Opus = paired, split-stratified bootstrap 95% CI. "
               "Cascade rows: escalated cases are answered by Opus 5.5 (A's instruction); $/1k includes both calls.\n",
               "| arm | right | wrong | esc | $/1k | " + " | ".join(f"net c={c:g}" for c in COSTS) + " | "
               + " | ".join(f"Δ vs Opus c={c:g} [95% CI]" for c in COSTS) + " | wrong X-only/Opus-only (p) |",
               "|---" * (5 + 2 * len(COSTS) + 1) + "|"]
        for name, by in rows_by_name.items():
            allr = [x for s in SEEDS for x in by[s]]
            t = tot(allr)
            e = {"right": t["right"], "wrong": t["wrong"], "esc": t["esc"], "usd_per_1k": round(1000 * t["usd"] / t["n"], 2),
                 "cost_x_T1": round(t["usd"] / t1usd, 2) if t["usd"] else 0.0,
                 "mean_in": round(t["in"] / t["n"], 1), "mean_out": round(t["out"] / t["n"], 1),
                 "net_c": {}, "vs_opus": {}}
            cells, dcells = [], []
            for c in COSTS:
                e["net_c"][str(c)] = round(t["right"] - t["wrong"] - c * t["esc"], 2)
                cells.append(f"{e['net_c'][str(c)]:g}")
                if name == "Claude Opus 5.5":
                    dcells.append("—")
                    continue
                p = paired([(by[s], opus[s]) for s in SEEDS], c)
                e["vs_opus"][str(c)] = {"d": round(p["d"], 2), "ci": [round(p["lo"], 2), round(p["hi"], 2)]}
                dcells.append(f"{p['d']:+g} [{p['lo']:+g}, {p['hi']:+g}]")
                if c == 0.0:
                    e["vs_opus_wrong"] = {"x_only": p["xw"], "opus_only": p["bw"], "p": p["pw"]}
            if "routed" in allr[0]:
                e["routed"] = sum(x["routed"] for x in allr)
            wcell = ("—" if name == "Claude Opus 5.5" else
                     f"{e['vs_opus_wrong']['x_only']} / {e['vs_opus_wrong']['opus_only']} (p={e['vs_opus_wrong']['p']:.2g})")
            md.append(f"| {name} | {t['right']} | {t['wrong']} | {t['esc']} | {e['usd_per_1k']:.2f} | "
                      + " | ".join(cells) + " | " + " | ".join(dcells) + f" | {wcell} |")
            sj[name] = e
        # what the escalated cases look like
        info = []
        for k, w in enumerate(reps):
            n = op = ar = 0
            for s in SEEDS:
                T = arm(task, w, s, "T")
                O = {r["id"]: r["verdict"] for r in opus[s]}
                Av = {r["id"]: r["verdict"] for r in arm(task, base, s, "A")}
                for r in T:
                    if r["verdict"] is None:
                        n += 1
                        op += O[r["id"]] is True
                        ar += Av[r["id"]] is True
            info.append({"run": k + 1, "escalated": n, "opus_right": op, "A_right": ar})
        ot = tot([x for s in SEEDS for x in opus[s]])
        js[label] = {"arms": sj, "escalated_cases": info, "opus_overall_accuracy": round(ot["right"] / ot["n"], 3)}
        md.append("\nCases T escalated: " + "; ".join(
            f"run {i['run']}: {i['escalated']} escalated, Opus right on {i['opus_right']}, A right on {i['A_right']}"
            for i in info) + f". Opus accuracy on all 360: {ot['right'] / ot['n']:.2f}.")
    return js, md


def trivial_baselines() -> tuple[dict, list[str]]:
    js, md = {}, ["\n## Trivial baselines (POST HOC)\n",
                  "Always escalate: net 0 by construction. Best constant answer: one label for every case, the most "
                  "frequent test label (an upper bound for a majority-class rule). MedCalc answers are numeric: n/a.\n",
                  "| task | always escalate | best constant answer | net (right / wrong) |", "|---|---|---|---|"]
    for task in ("rca", "cnli", "vuln", "medcalc"):
        if task == "medcalc":
            md.append("| medcalc | 0 | n/a | n/a |")
            js[task] = {"always_escalate": 0, "constant": None}
            continue
        lab, rows = best_constant(task)
        t = tot([x for s in SEEDS for x in rows[s]])
        js[task] = {"always_escalate": 0, "constant": {"label": lab, "right": t["right"], "wrong": t["wrong"], "net": t["net"]}}
        md.append(f"| {task} | 0 | {lab} | {t['net']} ({t['right']} / {t['wrong']}) |")
    return js, md


REPEATED = {("rca", "haiku"): ["haiku", "haiku-rep2", "haiku-rep3"],
            ("rca", "gpt41mini-free"): ["gpt41mini-free", "gpt41mini-free-rep2", "gpt41mini-free-rep3"],
            ("rca", "qwen3-free"): ["qwen3-free", "qwen3-free-rep2", "qwen3-free-rep3"],
            ("cnli", "qwen3-free"): ["qwen3-free", "qwen3-free-rep2", "qwen3-free-rep3"]}


def vs_always_escalate() -> tuple[dict, list[str]]:
    """T's net per optimisation run with its split-stratified bootstrap CI. Against always-escalate (net 0 on
    every case) the paired difference IS T's own per-case score, so this CI is the CI of T − always-escalate."""
    js, md = {}, ["\n## Metis against the always-escalate policy (POST HOC)\n",
                  "Δ vs always-escalate = T net (per-case scores, split-stratified bootstrap 95% CI).\n",
                  "| setting | A net | constant-answer net | T run 1 net [95% CI] | T run 2 | T run 3 |", "|---|---|---|---|---|---|"]
    consts = {t: best_constant(t)[1] for t in ("rca", "cnli", "vuln")}
    for task, w, label in SINGLE:
        runs = []
        for rw in REPEATED.get((task, w), [w]):
            per = [np.array([sc(r["verdict"]) for r in arm(task, rw, s, "T")]) for s in SEEDS if arm(task, rw, s, "T")]
            lo, hi = boot(per)
            runs.append({"net": float(sum(a.sum() for a in per)), "ci": [lo, hi]})
        a = tot([x for s in SEEDS for x in arm(task, w, s, "A")])
        cn = tot([x for s in SEEDS for x in consts[task][s]])["net"] if task in consts else None
        js[label] = {"A_net": a["net"], "constant_net": cn, "T_runs": runs}
        cells = [f"{r['net']:g} [{r['ci'][0]:+g}, {r['ci'][1]:+g}]" for r in runs] + ["—"] * (3 - len(runs))
        md.append(f"| {label} | {a['net']} | {'n/a' if cn is None else cn} | " + " | ".join(cells) + " |")
    return js, md


def run_vs_run() -> tuple[dict, list[str]]:
    js, md = {}, ["\n## Run-vs-run (same setting, independent optimisation runs; POST HOC)\n",
                  "| setting | runs | Δnet i−j [95% CI] | wrong i-only / j-only | p (2-sided McNemar) |", "|---|---|---|---|---|"]
    for task, base, reps, label in HEADLINE:
        rows = []
        for i in range(3):
            for j in range(i + 1, 3):
                p = paired([(arm(task, reps[i], s, "T"), arm(task, reps[j], s, "T")) for s in SEEDS])
                rows.append({"i": i + 1, "j": j + 1, "d": p["d"], "ci": [p["lo"], p["hi"]], "xw": p["xw"], "bw": p["bw"], "p": p["pw"]})
                md.append(f"| {label} | {i + 1} vs {j + 1} | {p['d']:+g} [{p['lo']:+g}, {p['hi']:+g}] | {p['xw']} / {p['bw']} | {p['pw']:.2g} |")
        js[label] = rows
    return js, md


def net_test_and_norecovery() -> tuple[dict, list[str]]:
    rows = []
    for task, w, label in SINGLE:
        pairs = [(arm(task, w, s, "T"), arm(task, w, s, "A")) for s in SEEDS if arm(task, w, s, "T") and arm(task, w, s, "A")]
        p = paired(pairs)
        pn = signflip(p["per"])

        def strip(rs):
            return [{**r, "verdict": None} if r.get("answer_recovered") else r for r in rs]
        q = paired([(strip(X), strip(B)) for X, B in pairs])
        nrec = sum(bool(r.get("answer_recovered")) for X, B in pairs for r in X + B)
        rows.append({"setting": label, "d": p["d"], "ci": [p["lo"], p["hi"]], "p_net": pn, "p_wrong": p["pw"],
                     "norec_d": q["d"], "norec_ci": [q["lo"], q["hi"]], "norec_p_wrong": q["pw"], "recovered_rows": nrec})
    for key in ("p_net", "p_wrong", "norec_p_wrong"):
        for r, h in zip(rows, holm([r[key] for r in rows])):
            r[key + "_holm"] = h
    md = ["\n## Net as a second endpoint, and sensitivity without answer recovery (T run 1 vs A; POST HOC)\n",
          "p_net = two-sided paired sign-flip randomisation test of the pooled per-case score difference (200,000 draws), "
          "Holm over the 16 single-turn settings. 'No recovery' = rows whose answer was recovered by the 1 Dec rule are "
          "scored as escalations again (both arms); p = McNemar on wrong answers, Holm over 16.\n",
          "| setting | Δnet [95% CI] | p_net | p_net Holm | p_wrong Holm | no-recovery Δnet [95% CI] | no-recovery p_wrong Holm | recovered rows (T+A) |",
          "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['setting']} | {r['d']:+g} [{r['ci'][0]:+g}, {r['ci'][1]:+g}] | {r['p_net']:.2g} | {r['p_net_holm']:.2g} | "
                  f"{r['p_wrong_holm']:.2g} | {r['norec_d']:+g} [{r['norec_ci'][0]:+g}, {r['norec_ci'][1]:+g}] | "
                  f"{r['norec_p_wrong_holm']:.2g} | {r['recovered_rows']} |")
    # GEPA verdict most affected by recovery (CTI-Bench Haiku)
    g = []
    for task, w, label in SINGLE:
        pairs = [(arm(task, w, s, "G"), arm(task, w, s, "T")) for s in SEEDS if arm(task, w, s, "G") and arm(task, w, s, "T")]
        if not pairs:
            continue
        p = paired(pairs)

        def strip(rs):
            return [{**r, "verdict": None} if r.get("answer_recovered") else r for r in rs]
        q = paired([(strip(X), strip(B)) for X, B in pairs])
        g.append({"setting": label, "d": p["d"], "ci": [p["lo"], p["hi"]], "norec_d": q["d"], "norec_ci": [q["lo"], q["hi"]]})
    md += ["\n### G − T with and without answer recovery\n", "| setting | Δnet G−T [95% CI] | no recovery [95% CI] |", "|---|---|---|"]
    md += [f"| {x['setting']} | {x['d']:+g} [{x['ci'][0]:+g}, {x['ci'][1]:+g}] | {x['norec_d']:+g} [{x['norec_ci'][0]:+g}, {x['norec_ci'][1]:+g}] |" for x in g]
    return {"T_vs_A": rows, "G_vs_T": g}, md


def optimisation_cost(sweep: dict) -> tuple[dict, list[str]]:
    """Worker training calls are tagged per setting in the ledger; rewriter calls are tagged per setting only for
    the Anthropic-API Sonnet runs (as an estimate). GPT-5 and Azure-Sonnet rewriter calls share one untagged pool
    per model, so those are apportioned by the number of rewriter calls each run made (rounds x K)."""
    led = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
    pool = collections.defaultdict(lambda: [0.0, 0])
    for r in led:
        if r["tag"] == "optimiser_transform":
            pool[r["model"]][0] += r["usd"]
            pool[r["model"]][1] += 1
    per_call = {m: v[0] / v[1] for m, v in pool.items()}
    out, md = {}, ["\n## Approximate optimisation cost per split and break-even against Opus 5.5 (POST HOC)\n",
                   "| setting | run | worker training $ (measured) | rewriter $ | rewriter basis | $ per split | Opus − T $/case | break-even cases per split |",
                   "|---|---|---|---|---|---|---|---|"]
    for task, base, reps, label in HEADLINE:
        sj = sweep[label]["arms"]
        opus_pc = sj["Claude Opus 5.5"]["usd_per_1k"] / 1000
        for k, w in enumerate(reps):
            train = sum(r["usd"] for r in led if re.fullmatch(rf"{task}_{re.escape(w)}_seed\d+_T_train", r["tag"]))
            est = sum(r["usd"] for r in led if re.fullmatch(rf"{task}_{re.escape(w)}_seed\d+_T_transform_est", r["tag"]))
            calls = 0
            for s in SEEDS:
                calls += 2 * f(task, w, s)["arms"]["T"]["rewrite_rounds"]
            opt = f(task, w, SEEDS[0]).get("optimiser")
            if est:
                rew, basis = est, "Sonnet 5.5 (Anthropic API), logged estimate"
            else:
                model = {"gpt5": "gpt5", "sonnet_az": "sonnet_azure"}.get(opt, "gpt5")
                rew, basis = calls * per_call[model], f"{calls} calls × pool mean ${per_call[model]:.3f} ({model})"
            ps = (train + rew) / 3
            t_pc = sj[f"T run {k + 1}"]["usd_per_1k"] / 1000
            be = ps / (opus_pc - t_pc)
            out[f"{label} run {k + 1}"] = {"train_usd": round(train, 2), "rewriter_usd": round(rew, 2), "basis": basis,
                                           "per_split_usd": round(ps, 2), "break_even_cases": round(be)}
            md.append(f"| {label} | {k + 1} | {train:.2f} | {rew:.2f} | {basis} | {ps:.2f} | {opus_pc - t_pc:.4f} | {be:.0f} |")
    return out, md


# ------------------------------------------------------------------------------------------- LaTeX
def _n(x: float) -> str:
    s = f"{x:g}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def _d(x: float) -> str:
    s = f"{x:+g}"
    return ("$-$" + s[1:]) if s.startswith("-") else ("$+$" + s[1:] if x != 0 else "0")


def latex(sweep: dict, triv: dict) -> str:
    L = ["% Generated by scripts/paper_posthoc.py. Do not edit by hand."]
    L += [r"\begin{table}[t]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.4pt}",
          r"\caption{Post hoc: net when an escalation costs $c$ (net$_c$ = right $-$ wrong $-$ $c\cdot$escalated), on the "
          r"two headline settings (360 case-runs). $\Delta$ vs Opus: paired difference with the split-stratified 95\% "
          r"bootstrap CI. Cascade: the cheap worker with \tw{} answers, and each case it escalates is answered by Opus 5.5 "
          r"with A's instruction; \$/1k counts both calls. The A $\to$ Opus row is the same cascade with the unchanged "
          r"instruction. Constant answer: one label for every case (test sets are class-balanced, so every label gives "
          r"the same net). All rows in this table were defined after the results.}",
          r"\label{tab:sweep}",
          r"\resizebox{\linewidth}{!}{\begin{tabular}{@{}lrrrrrrlll@{}}", r"\toprule",
          r" & & & & & \multicolumn{2}{c}{net$_c$} & \multicolumn{3}{c}{$\Delta$net$_c$ vs Opus 5.5 [95\% CI]} \\",
          r"\cmidrule(lr){6-7}\cmidrule(l){8-10}",
          r"Arm & Right & Wrong & Esc. & \$/1k & $c{=}0.25$ & $c{=}0.5$ & $c{=}0$ & $c{=}0.25$ & $c{=}0.5$ \\", r"\midrule"]
    order = ["A (unchanged)", "T run 1", "T run 2", "T run 3", "Claude Opus 5.5", "Claude Fable 5.2", "GPT-5",
             "Cascade: T run 1 → Opus", "Cascade: T run 2 → Opus", "Cascade: T run 3 → Opus", "Cascade: A → Opus (control)",
             "Always escalate"]
    for task, base, reps, label in HEADLINE:
        L.append(r"\multicolumn{10}{@{}l}{\textit{" + label + r"}} \\")
        arms = sweep[label]["arms"]
        names = order + [k for k in arms if k.startswith("Constant")]
        for name in names:
            e = arms[name]
            if name.startswith("Cascade") and label.startswith("ContractNLI"):
                continue   # T escalates 0, 0 and 1 cases on ContractNLI; the cascade equals T there
            shown = (name.replace("Claude ", "").replace("Cascade: ", "Cascade ").replace("→", r"$\to$")
                     .replace(" (control)", "").replace("A (unchanged)", "A")
                     .replace("NOT_MENTIONED", "not mentioned").replace("_", r"\_"))
            cells = [shown, str(e["right"]), str(e["wrong"]), str(e["esc"]), f"{e['usd_per_1k']:.2f}",
                     _n(e["net_c"]["0.25"]), _n(e["net_c"]["0.5"])]
            for c in ("0.0", "0.25", "0.5"):
                if name == "Claude Opus 5.5":
                    cells.append("--")
                else:
                    v = e["vs_opus"][c]
                    cells.append(f"{_d(v['d'])} [{_d(v['ci'][0])}, {_d(v['ci'][1])}]")
            L.append(" & ".join(cells) + r" \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L += [r"\end{tabular}}", r"\end{table}"]
    return "\n".join(L) + "\n"


def latex_appendix(vae: dict, nt: dict) -> str:
    net = {r["setting"]: r for r in nt["T_vs_A"]}
    L = [r"\begin{table}[h]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Post hoc: \tw{} against trivial policies, and net as a second endpoint (T run 1 against A). "
         r"Always escalate scores 0 on every case, so T's net with its split-stratified 95\% bootstrap CI is also its "
         r"paired difference from that policy; runs 2--3 are given where they exist. Constant: one label for every case "
         r"(the most frequent test label; MedCalc is numeric). $p_\text{net}$: two-sided paired sign-flip test of the "
         r"per-case score difference T $-$ A, Holm over the 16 settings. $p_\text{wrong}$ without recovery: the "
         r"McNemar wrong-answer test of Table~\ref{tab:main} (Holm over 16) with the 1 December answer-recovery rule "
         r"undone. These analyses were added in draft 5, after the results.}",
         r"\label{tab:trivial}",
         r"\resizebox{\linewidth}{!}{\begin{tabular}{@{}lrrlllll@{}}", r"\toprule",
         r"Setting & A & Constant & T run 1 [95\% CI] & T run 2 & T run 3 & $p_\text{net}$ (Holm) & $p_\text{wrong}$ no recov.\ (Holm) \\",
         r"\midrule"]
    for task, w, label in SINGLE:
        v = vae[label]
        runs = [f"{_n(r['net'])} [{_n(r['ci'][0])}, {_n(r['ci'][1])}]" for r in v["T_runs"]]
        runs += ["--"] * (3 - len(runs))
        r = net[label]
        pn = r["p_net_holm"]
        pw = r["norec_p_wrong_holm"]
        fmt = lambda p: ("$<10^{-3}$" if p < 1e-3 else f"{p:.2g}")  # noqa: E731
        L.append(" & ".join([label.replace(" / ", " "), _n(v["A_net"]), "n/a" if v["constant_net"] is None else _n(v["constant_net"]),
                             *runs, fmt(pn), fmt(pw)]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(L) + "\n"


def mean_of_runs() -> tuple[dict, list[str]]:
    """The three optimisation runs as one statistic: per-case score averaged over runs 1-3, paired against a
    comparison arm (split-stratified bootstrap). Answers 'Metis on this setting' rather than 'this instruction'."""
    js, md = {}, ["\n## Mean of the three optimisation runs, paired (POST HOC)\n",
                  "| setting | comparison | mean T net | Δ (mean T − X) [95% CI] |", "|---|---|---|---|"]
    for task, base, reps, label in HEADLINE:
        for name, a in (("A", "A"), ("Opus 5.5", "F_opus55"), ("Fable 5.2", "F_fable52"), ("GPT-5", "F")):
            per, tsum = [], 0.0
            for s in SEEDS:
                B = {r["id"]: r["verdict"] for r in arm(task, base, s, a)}
                Ts = [{r["id"]: r["verdict"] for r in arm(task, w, s, "T")} for w in reps]
                ids = list(B)
                m = np.array([np.mean([sc(T[i]) for T in Ts]) for i in ids])
                tsum += m.sum()
                per.append(m - np.array([sc(B[i]) for i in ids]))
            lo, hi = boot(per)
            d = float(sum(x.sum() for x in per))
            js[f"{label} vs {name}"] = {"mean_T_net": round(tsum, 1), "d": round(d, 1), "ci": [round(lo, 1), round(hi, 1)]}
            md.append(f"| {label} | {name} | {tsum:.1f} | {d:+.1f} [{lo:+.1f}, {hi:+.1f}] |")
    return js, md


def leakage_scan() -> tuple[dict, list[str]]:
    """Exported T/TP/TC/GT instructions vs the stored test inputs of the same split: shared 8-word sequences and
    shared long numbers (>= 4 digits incl. decimals) that do not occur in the starting instruction and occur in
    at most 5% of the task's test inputs (i.e. are not template text).

    RELEASE NOTE: this scan needs the evolved instructions and the case inputs, and neither is in this release.
    The counts below were computed by the private copy of this script and are read from data/leakage_scan.json;
    the matching text (8-word sequences and numbers) is withheld because it is part of evolved instructions."""
    res = json.loads(LEAKAGE.read_text())
    res.pop("note", None)
    md = ["\n## Leakage scan: exported instructions vs test inputs of the same split (POST HOC)\n",
          f"{res['instructions']} exported instructions scanned. Shared rare 8-word sequences: "
          f"{len(res['with_shared_8gram'])}; shared rare long numbers: {len(res['with_shared_number'])}. "
          "(Precomputed; the matching text is withheld in this release.)\n"]
    md += [f"- 8-gram: {x['file']} {x['arm']} ({x['n']})" for x in res["with_shared_8gram"]]
    md += [f"- number: {x['file']} {x['arm']} ({x['n_listed']} listed)" for x in res["with_shared_number"]]
    return res, md


def endpoints() -> tuple[dict, list[str]]:
    """Which provider served each arm in the two headline settings (from the spend ledger tags)."""
    led = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
    out = collections.defaultdict(lambda: collections.Counter())
    for r in led:
        m = re.fullmatch(r"(rca_haiku(?:-rep\d)?|cnli_qwen3-free(?:-rep\d)?)_seed\d+_(.+)", r["tag"])
        if m:
            out[(m.group(1), m.group(2))][f"{r['provider']}:{r['model']}"] += 1
    md = ["\n## Endpoint per arm, headline settings (from ledger tags; call counts)\n", "| file family | tag | provider:model (calls) |", "|---|---|---|"]
    js = {}
    for (fam, tag), c in sorted(out.items()):
        js[f"{fam} {tag}"] = dict(c)
        md.append(f"| {fam} | {tag} | {', '.join(f'{k} ({v})' for k, v in c.items())} |")
    return js, md


def dev_case_ids(task_prefix: str = "rca") -> set[str]:
    """Every case id (train or test) used by a 26 Nov development run of TeleLogs (released as ids only)."""
    assert task_prefix == "rca"
    return set(json.loads(DEV_IDS.read_text())["ids"])


def dev_contamination() -> tuple[dict, list[str]]:
    """TeleLogs Haiku: T (each run, and the mean of runs 1-3) vs A, A0, AE, Opus 5.5, Fable 5.2 on test cases that
    no development run ever used. Split-stratified paired bootstrap as elsewhere; wrong = wrong answers."""
    dev = dev_case_ids("rca")
    task, base, reps = "rca", "haiku", ["haiku", "haiku-rep2", "haiku-rep3"]
    clean = {s: [r["id"] for r in arm(task, base, s, "A") if r["id"] not in dev] for s in SEEDS}
    counts = {s: {"test": len(arm(task, base, s, "A")), "clean": len(clean[s])} for s in SEEDS}
    comps = (("A", "A"), ("A0", "A0"), ("AW", "AE"), ("Opus 5.5", "F_opus55"), ("Fable 5.2", "F_fable52"))
    js = {"dev_ids": len(dev), "per_split": counts, "rows": {}}
    md = ["\n## Development-contamination sensitivity: TeleLogs Haiku on never-used test cases (POST HOC)\n",
          f"Development runs (26 Nov, data/dev_case_ids_rca.json) used {len(dev)} TeleLogs case ids (train + test). "
          "Clean test cases per split: " + ", ".join(f"split {s} {counts[s]['clean']}/{counts[s]['test']}" for s in SEEDS) + ".\n",
          "| T | comparison | T net (wrong) | X net (wrong) | Δnet [95% CI] | wrong T-only / X-only | p_wrong (McNemar) |",
          "|---|---|---|---|---|---|---|"]
    for k, w in enumerate(reps + ["mean"]):
        tname = f"run {k + 1}" if w != "mean" else "mean of 3"
        for name, a in comps:
            per, tn, tw, xn, xw, xo, to = [], 0.0, 0.0, 0, 0, 0, 0
            for s in SEEDS:
                if not clean[s]:
                    continue
                X = {r["id"]: r["verdict"] for r in arm(task, base, s, a)}
                if w == "mean":
                    Ts = [{r["id"]: r["verdict"] for r in arm(task, rw, s, "T")} for rw in reps]
                    tv = {i: float(np.mean([sc(T[i]) for T in Ts])) for i in clean[s]}
                    twr = {i: float(np.mean([T[i] is False for T in Ts])) for i in clean[s]}
                else:
                    T = {r["id"]: r["verdict"] for r in arm(task, w, s, "T")}
                    tv = {i: sc(T[i]) for i in clean[s]}
                    twr = {i: float(T[i] is False) for i in clean[s]}
                    to += sum(T[i] is False and X[i] is not False for i in clean[s])
                    xo += sum(X[i] is False and T[i] is not False for i in clean[s])
                per.append(np.array([tv[i] - sc(X[i]) for i in clean[s]]))
                tn += sum(tv.values()); tw += sum(twr.values())
                xn += sum(sc(X[i]) for i in clean[s]); xw += sum(X[i] is False for i in clean[s])
            lo, hi = boot(per)
            d = float(sum(x.sum() for x in per))
            row = {"T_net": round(tn, 2), "T_wrong": round(tw, 2), "X_net": xn, "X_wrong": xw, "d": round(d, 2),
                   "ci": [round(lo, 2), round(hi, 2)]}
            if w != "mean":
                row.update({"wrong_T_only": to, "wrong_X_only": xo, "p_wrong": mcnemar(to, xo)})
            js["rows"][f"T {tname} vs {name}"] = row
            pw = f"{row['wrong_T_only']} / {row['wrong_X_only']} | {row['p_wrong']:.2g}" if w != "mean" else "— | —"
            md.append(f"| {tname} | {name} | {tn:g} ({tw:g}) | {xn:g} ({xw}) | {d:+g} [{lo:+g}, {hi:+g}] | {pw} |")
    return js, md


def latex_dev(dc: dict) -> str:
    c = dc["per_split"]
    L = ["% Generated by scripts/paper_posthoc.py. Do not edit by hand.",
         r"\begin{table}[h]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{Post hoc, development-contamination sensitivity: TeleLogs, Claude Haiku 5.5, restricted to the test "
         r"cases that no 26 November development run used as a training or test case (" + str(dc["dev_ids"]) + r" case ids "
         r"were used there). Clean cases: " + ", ".join(str(c[s]["clean"]) for s in SEEDS[:-1]) + f" and {c[SEEDS[-1]]['clean']}"
         + r" of 120 in splits " + ", ".join(map(str, SEEDS[:-1])) + f" and {SEEDS[-1]}" + r". Net = right $-$ wrong (wrong answers in brackets). "
         r"$\Delta$: T $-$ X, paired, with the 95\% bootstrap CI; $p_\text{wrong}$: two-sided McNemar on wrong answers, "
         r"unadjusted. Mean of 3: per-case score averaged over the three optimisation runs.}",
         r"\label{tab:devclean}",
         r"\resizebox{\linewidth}{!}{\begin{tabular}{@{}llrrlrl@{}}", r"\toprule",
         r"T & vs X & T net (wrong) & X net (wrong) & $\Delta$net [95\% CI] & wrong T/X only & $p_\text{wrong}$ \\", r"\midrule"]
    fmt = lambda p: ("$<10^{-3}$" if p < 1e-3 else f"{p:.2g}")  # noqa: E731
    r1 = lambda v: round(v, 1) if v != int(v) else int(v)  # noqa: E731
    for key, r in dc["rows"].items():
        t, x = key[2:].split(" vs ")
        pw = (f"{r['wrong_T_only']}/{r['wrong_X_only']}", fmt(r["p_wrong"])) if "p_wrong" in r else ("--", "--")
        L.append(" & ".join([t, x, f"{_n(r1(r['T_net']))} ({_n(r1(r['T_wrong']))})", f"{_n(r['X_net'])} ({r['X_wrong']})",
                             f"{_d(r1(r['d']))} [{_d(r1(r['ci'][0]))}, {_d(r1(r['ci'][1]))}]", pw[0], pw[1]]) + r" \\")
        if x == "Fable 5.2" and t != "mean of 3":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(L) + "\n"


def main() -> None:
    for p in (OUT_MD, OUT_TEX):
        os.makedirs(p.parent, exist_ok=True)
    sweep, md1 = sweep_and_cascade()
    triv, md2 = trivial_baselines()
    rvr, md3 = run_vs_run()
    nt, md4 = net_test_and_norecovery()
    oc, md5 = optimisation_cost(sweep)
    vae, md6 = vs_always_escalate()
    mor, md7 = mean_of_runs()
    leak, md8 = leakage_scan()
    ends, md9 = endpoints()
    dc, md10 = dev_contamination()
    js = {"_meta": {"generated_by": "scripts/paper_posthoc.py", "status": "POST HOC (defined after results)",
                    "escalation_costs": COSTS, "bootstrap": "split-stratified paired percentile, 10,000 draws, numpy seed 0"},
          "sweep_cascade": sweep, "trivial": triv, "run_vs_run": rvr, "net_test": nt, "optimisation_cost": oc,
          "vs_always_escalate": vae, "mean_of_runs": mor, "leakage_scan": leak, "endpoints": ends, "dev_contamination": dc}
    OUT_JSON.write_text(json.dumps(js, indent=1, default=float))
    OUT_MD.write_text("# Post-hoc robustness analyses (generated by scripts/paper_posthoc.py)\n\n"
                      "Every analysis in this file was defined after the results were seen.\n"
                      + "\n".join(md1 + md2 + md6 + md7 + md3 + md4 + md5 + md8 + md9 + md10) + "\n")
    OUT_TEX.write_text(latex(sweep, triv))
    OUT_TEX_APP.write_text("% Generated by scripts/paper_posthoc.py. Do not edit by hand.\n" + latex_appendix(vae, nt))
    OUT_TEX_DEV.write_text(latex_dev(dc))
    print("\n".join(md10))


if __name__ == "__main__":
    main()
