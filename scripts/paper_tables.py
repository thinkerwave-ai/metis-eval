"""Paper tables + paired statistics from data/results/*.json.

For every task and worker: per-arm totals over all splits (right / wrong / escalated / net /
precision / $ per 1k cases / tokens per case), and for every arm vs the baseline A, paired on the
same held-out cases:
  - net difference with a 95% bootstrap CI (cases resampled within each split, 10,000 draws)
  - McNemar exact test on "right" (A right & X not vs X right & A not)
  - McNemar exact test on "wrong" (fewer wrong answers is the precision claim)
  - token ratio vs A (the token-optimisation claim)

Usage: python scripts/paper_tables.py [--md outputs/TABLES.md] [--json outputs/headline_numbers.json]
No model calls; reads result files only.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
from math import comb
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "data/results"
LEDGER = REPO / "data/spend_ledger.jsonl"


def mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value (binomial on discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def sc(v) -> int:
    return 1 if v is True else (-1 if v is False else 0)


def load() -> dict:
    data: dict = {}
    for f in sorted(glob.glob(str(RES / "*_seed*.json"))):
        d = json.loads(Path(f).read_text())
        task = Path(f).name.split("_")[0]
        data.setdefault((task, d["worker"]), {})[d["seed"]] = d
    return data


def boot_ci(pairs_by_split: list[list[int]], draws: int = 10000, seed: int = 0) -> tuple[int, int]:
    """Paired percentile bootstrap of the POOLED SUM of per-case differences: cases are resampled with
    replacement within each split (stratified by split), 10,000 draws; CI = sorted draws at index
    int(0.025*draws) and int(0.975*draws). numpy RNG (seed 0)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    tot = np.zeros(draws, dtype=np.int64)
    for diffs in pairs_by_split:
        a = np.asarray(diffs, dtype=np.int64)
        if len(a):
            tot += a[rng.integers(0, len(a), size=(draws, len(a)))].sum(axis=1)
    tot.sort()
    return int(tot[int(0.025 * draws)]), int(tot[int(0.975 * draws)])


def boot_ci_clustered(diffs_by_case: dict[str, list[int]], draws: int = 10000, seed: int = 0) -> tuple[int, int]:
    """Case-clustered sensitivity: test sets of different splits share cases, so resample DISTINCT case ids
    (with replacement, n = number of distinct ids) and carry every split appearance of a drawn case with it.
    Statistic = pooled sum of differences, as in boot_ci."""
    import numpy as np
    rng = np.random.default_rng(seed)
    per = np.asarray([sum(v) for v in diffs_by_case.values()], dtype=np.int64)
    if not len(per):
        return 0, 0
    tot = np.sort(per[rng.integers(0, len(per), size=(draws, len(per)))].sum(axis=1))
    return int(tot[int(0.025 * draws)]), int(tot[int(0.975 * draws)])


def _norm(a: str) -> str:
    a = re.sub(r"[^A-Z0-9]", "", (a or "").upper())
    return "ESC" if (not a or a.startswith("ESCALATE") or a.startswith("UNKNOWN")) else a


def _kappa(x: list[str], y: list[str]) -> float:
    n = len(x)
    po = sum(i == j for i, j in zip(x, y)) / n
    cats = set(x) | set(y)
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def determinism() -> str:
    """Run-to-run consistency for arms with repeats: original run + N reruns of the same instruction."""
    rows = ["\n## Determinism (same instruction, same cases, repeated runs)\n",
            "| task / worker / split | arm | runs | identical answer in all runs | mean pairwise κ | net per run | sd |",
            "|---|---|---|---|---|---|---|"]
    for f in sorted(glob.glob(str(RES / "*_seed*.json"))):
        d = json.loads(Path(f).read_text())
        for arm, reps in d.get("repeats", {}).items():
            base = d["arms"][arm]["results"]
            ids = [r["id"] for r in base]
            runs = [[_norm(r.get("answer", "")) for r in base]] + [[_norm(rp["answers"].get(i, "")) for i in ids] for rp in reps]
            nets = [d["arms"][arm]["test"]["net"]] + [rp["test"]["net"] for rp in reps]
            same = sum(len({run[k] for run in runs}) == 1 for k in range(len(ids))) / len(ids)
            ks = [_kappa(runs[i], runs[j]) for i in range(len(runs)) for j in range(i + 1, len(runs))]
            m = sum(nets) / len(nets)
            sd = (sum((v - m) ** 2 for v in nets) / max(1, len(nets) - 1)) ** 0.5
            rows.append(f"| {Path(f).stem} | {arm} | {len(runs)} | {same:.0%} | {sum(ks) / len(ks):.2f} | "
                        f"{', '.join(map(str, nets))} | {sd:.1f} |")
    return "\n".join(rows)


def build(md_path: Path | None) -> str:
    """Per-setting blocks (all arms; paired p-values in these blocks are two-sided and unadjusted), then the
    corrected main/frontier/GEPA/cost/repeats/expert/consistency tables."""
    out = [extra_tables(), "\n# Per-setting detail (all arms; paired tests two-sided, unadjusted)\n"]
    for (task, worker), splits in sorted(load().items()):
        seeds = sorted(splits)
        arms = sorted({a for d in splits.values() for a in d["arms"]}, key=lambda a: "AFTGP".find(a[0]) * 10 + len(a))
        out.append(f"\n### {task} / {worker}  (splits: {', '.join(map(str, seeds))})\n")
        out.append("| arm | splits | right | wrong | esc | net | precision | $/1k cases | tok/case |")
        out.append("|---|---|---|---|---|---|---|---|---|")
        for a in arms:
            rs = [splits[s]["arms"][a] for s in seeds if a in splits[s]["arms"]]
            t = {k: sum(r["test"][k] for r in rs) for k in ("right", "wrong", "escalated", "n")}
            usd = sum(r["test"]["usd"] for r in rs)
            tok = sum(x.get("in", 0) + x.get("out", 0) for r in rs for x in r["results"])
            name = a + (f" ({rs[0].get('model')})" if a.startswith("F") else "")
            out.append(f"| {name} | {len(rs)} | {t['right']} | {t['wrong']} | {t['escalated']} | "
                       f"{t['right'] - t['wrong']} | {t['right'] / max(1, t['right'] + t['wrong']):.2f} | "
                       f"{1000 * usd / max(1, t['n']):.2f} | {tok / max(1, t['n']):.0f} |")
        for base in ("A", "A0"):
            if not any(base in d["arms"] for d in splits.values()):
                continue
            out.extend(_paired(splits, seeds, arms, base))
    out.append(determinism())
    text = "\n".join(out)
    if md_path:
        md_path.write_text("# Paper tables (generated by scripts/paper_tables.py)\n\n"
                           "All p-values are two-sided exact McNemar. Holm corrections are applied only where a table "
                           "says so, and each such table states its Holm family. Per-setting blocks below are "
                           "unadjusted and descriptive. Results directory: " + str(RES.relative_to(REPO)) + "\n"
                           + text + "\n")
    return text


def _paired(splits: dict, seeds: list, arms: list, base: str) -> list[str]:
    out = []
    out.append(f"\nPaired vs {base} (same cases, splits where both arms exist; two-sided exact McNemar, unadjusted):\n")
    out.append(f"| arm | splits | Δnet | 95% CI | right: X-only / {base}-only (p) | wrong: X-only / {base}-only (p) | tokens vs {base} |")
    out.append("|---|---|---|---|---|---|---|")
    for a in arms:
        if a == base or (base == "A0" and (a == "A" or a.startswith("F"))):
            continue
        per_split, xr, ar, xw, aw, tx, ta, used = [], 0, 0, 0, 0, 0, 0, 0
        for s in seeds:
            arm_d = splits[s]["arms"]
            if a not in arm_d or base not in arm_d:
                continue
            used += 1
            A = {r["id"]: r for r in arm_d[base]["results"]}
            X = {r["id"]: r for r in arm_d[a]["results"]}
            ids = [i for i in A if i in X]
            per_split.append([sc(X[i]["verdict"]) - sc(A[i]["verdict"]) for i in ids])
            for i in ids:
                xa, aa = X[i]["verdict"], A[i]["verdict"]
                xr += (xa is True and aa is not True)
                ar += (aa is True and xa is not True)
                xw += (xa is False and aa is not False)
                aw += (aa is False and xa is not False)
                tx += X[i].get("in", 0) + X[i].get("out", 0)
                ta += A[i].get("in", 0) + A[i].get("out", 0)
        if not used:
            continue
        lo, hi = boot_ci(per_split)
        out.append(f"| {a} | {used} | {sum(map(sum, per_split)):+d} | [{lo:+d}, {hi:+d}] | "
                   f"{xr} / {ar} (p={mcnemar(xr, ar):.3g}) | {xw} / {aw} (p={mcnemar(xw, aw):.3g}) | "
                   f"{tx / max(1, ta):.2f}x |")
    return out


# ---------------------------------------------------------------------------------------------------------
# 1 Dec 2026 tables: cost vs reliability, optimiser repeats, rewriter cross-check, expert baseline,
# consistency (run-to-run, agree-or-escalate, consistency fitness), spend. Read-only, no model calls.
# ---------------------------------------------------------------------------------------------------------

SEEDS = (7, 11, 23)
HEADLINE = [("rca", "haiku", "TeleLogs / Haiku 5.5 (fixed format)"), ("cnli", "qwen3-free", "ContractNLI / Qwen3 (free format)")]
REPEATED = [("rca", "haiku", "TeleLogs / Haiku (Sonnet 5.5 rewriter)"), ("rca", "gpt41mini-free", "TeleLogs / GPT-4.1-mini"),
            ("rca", "qwen3-free", "TeleLogs / Qwen3"), ("cnli", "qwen3-free", "ContractNLI / Qwen3")]
CONSIST = [("rca", "haiku", "TeleLogs / Haiku"), ("rca", "qwen3-free", "TeleLogs / Qwen3"), ("cnli", "qwen3-free", "ContractNLI / Qwen3")]


_CACHE: dict = {}


def _f(task: str, worker: str, seed: int) -> dict | None:
    p = RES / f"{task}_{worker}_seed{seed}.json"
    if p not in _CACHE:
        _CACHE[p] = json.loads(p.read_text()) if p.exists() else None
    return _CACHE[p]


def _tot(results: list[dict]) -> dict:
    r = sum(x["verdict"] is True for x in results)
    w = sum(x["verdict"] is False for x in results)
    return {"right": r, "wrong": w, "esc": len(results) - r - w, "n": len(results), "net": r - w,
            "prec": r / max(1, r + w), "usd": sum(x.get("usd", 0.0) for x in results)}


def _pair(pairs: list[tuple[list[dict], list[dict]]], clustered: bool = False) -> dict:
    """pairs = [(X results, B results) per split]; paired on case id. Returns Δnet + split-stratified bootstrap
    CI, two-sided exact McNemar counts/p on right and on wrong, case-run and distinct-case counts, and (if
    clustered) the case-clustered bootstrap CI."""
    per, xr, br, xw, bw = [], 0, 0, 0, 0
    by_case: dict[str, list[int]] = {}
    for X, Bs in pairs:
        Xd, Bd = {r["id"]: r["verdict"] for r in X}, {r["id"]: r["verdict"] for r in Bs}
        ids = [i for i in Bd if i in Xd]
        per.append([sc(Xd[i]) - sc(Bd[i]) for i in ids])
        for i in ids:
            xv, bv = Xd[i], Bd[i]
            by_case.setdefault(i, []).append(sc(xv) - sc(bv))
            xr += (xv is True and bv is not True); br += (bv is True and xv is not True)
            xw += (xv is False and bv is not False); bw += (bv is False and xv is not False)
    lo, hi = boot_ci(per) if per else (0, 0)
    out = {"d": sum(map(sum, per)), "lo": lo, "hi": hi, "xr": xr, "br": br, "pr": mcnemar(xr, br),
           "xw": xw, "bw": bw, "pw": mcnemar(xw, bw), "case_runs": sum(map(len, per)), "distinct": len(by_case),
           "splits": len(per)}
    if clustered:
        out["clo"], out["chi"] = boot_ci_clustered(by_case)
    return out


def _pstr(p: dict) -> str:
    return (f"{p['d']:+d} [{p['lo']:+d}, {p['hi']:+d}] | {p['xw']} / {p['bw']} (p={p['pw']:.2g}) | "
            f"{p['xr']} / {p['br']} (p={p['pr']:.2g})")


def _holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def _as_results(ids: list[str], answers: dict, verdicts: dict) -> list[dict]:
    return [{"id": i, "answer": answers.get(i, ""), "verdict": verdicts.get(i)} for i in ids]


def _runs(arm_d: dict) -> list[list[dict]]:
    """Original test run + the test_reruns of the same instruction, as per-case result lists in one id order."""
    base = arm_d["results"]
    ids = [r["id"] for r in base]
    return [base] + [_as_results(ids, rr["answers"], rr["verdicts"]) for rr in arm_d.get("test_reruns", [])]


def _agree(runs: list[list[dict]], need: int) -> tuple[list[dict], int]:
    """Agree-or-escalate: answer only if at least `need` runs give the same non-escalate answer, else ESCALATE.
    Returns per-case results and the number of agreeing cases whose verdicts nevertheless differed (should be 0)."""
    out, odd = [], 0
    for rs in zip(*runs):
        groups: dict = {}
        for r in rs:
            a = _norm(r.get("answer", ""))
            if a != "ESC":
                groups.setdefault(a, []).append(r)
        best = max(groups.values(), key=len) if groups else []
        if len(best) >= need:
            vs = {r["verdict"] for r in best}
            odd += len(vs) > 1
            out.append({"id": rs[0]["id"], "verdict": best[0]["verdict"]})
        else:
            out.append({"id": rs[0]["id"], "verdict": None})
    return out, odd


def _row(t: dict) -> str:
    return f"{t['right']} | {t['wrong']} | {t['esc']} | {t['net']} | {t['prec']:.2f}"


def cost_table() -> list[str]:
    out = ["\n## Cost vs reliability (headline settings; 3 splits pooled = 360 case-runs)\n",
           "Agent run cost only (per-result usd at list price); the one-off optimisation cost of T is excluded. "
           "Cost × T = this arm's $/1k ÷ T rep1's $/1k. T was optimised three times independently (rep1-3); every "
           "frontier comparison is given against each run. Δnet = arm − T (positive = arm beats T), paired on the same "
           "cases; CI = split-stratified bootstrap; [clustered] = distinct-case bootstrap. p = two-sided exact McNemar "
           "on wrong answers, unadjusted. The two settings were chosen after seeing where T helped most (post hoc).\n"]
    names = {"A": "A (cheap worker, gen-0 instruction)", "AE": "AE (cheap worker, expert-written instruction)",
             "T": "T (cheap worker + Metis)", "F_opus55": "F Opus 5.5 (gen-0 instruction)",
             "F_fable52": "F Fable 5.2 (gen-0 instruction)", "F": "F GPT-5 (gen-0 instruction)"}
    head = {}
    for task, worker, label in HEADLINE:
        reps = REP_WORKERS.get((task, worker), [worker])
        ds = [_f(task, worker, s) for s in SEEDS]
        tusd = sum(_tot(d["arms"]["T"]["results"])["usd"] for d in ds) / sum(len(d["arms"]["T"]["results"]) for d in ds)
        hdr = " | ".join(f"Δnet vs T rep{k + 1} [95% CI] [clustered] | wrong arm-only / T-only (p)" for k in range(len(reps)))
        out += [f"\n### {label}\n", f"| arm | splits | right | wrong | esc | net | precision | $/1k cases | cost × T | {hdr} |",
                "|---" * (9 + 2 * len(reps)) + "|"]
        rows = [("A", worker), ("AE", worker)] + [("T", w) for w in reps] + [("F_opus55", worker), ("F_fable52", worker), ("F", worker)]
        hl = head.setdefault(label, {})
        for k, (arm, w) in enumerate(rows):
            have = [s for s in SEEDS if _f(task, w, s) and arm in _f(task, w, s)["arms"]]
            if not have:
                continue
            res = [x for s in have for x in _f(task, w, s)["arms"][arm]["results"]]
            t = _tot(res)
            per1k = 1000 * t["usd"] / t["n"]
            model = f" [{_f(task, w, have[0])['arms'][arm].get('model')}]" if arm == "F" else ""
            name = names[arm] + (f" rep{reps.index(w) + 1}" if arm == "T" else "") + model
            cells = []
            entry = {"net": t["net"], "right": t["right"], "wrong": t["wrong"], "esc": t["esc"], "prec": round(t["prec"], 4),
                     "usd_per_1k": round(per1k, 2), "cost_x_T": round(per1k / (1000 * tusd), 2), "vs_T": {}}
            for j, tw in enumerate(reps):
                if arm == "T" and w == tw:
                    cells.append("— | —")
                    continue
                p = cmp_(task, w, arm, tw, "T")
                cells.append(f"{p['d']:+d} [{p['lo']:+d}, {p['hi']:+d}] [{p['clo']:+d}, {p['chi']:+d}] | "
                             f"{p['xw']} / {p['bw']} (p={p['pw']:.2g})")
                entry["vs_T"][f"rep{j + 1}"] = _pj(p)
            hl[name] = entry
            out.append(f"| {name} | {len(have)} | {_row(t)} | {per1k:.2f} | {per1k / (1000 * tusd):.1f}x | {' | '.join(cells)} |")
    HEAD["cost_headline"] = head
    return out


def repeats_table() -> list[str]:
    out = ["\n## Optimiser repeats (same split, independent optimisation runs; rep1 = original file)\n",
           "T test net per split and run. Mean ± SD is over the 3 runs. Paired tests pool the 3 splits (360 cases) "
           "against A and A0 of the same split.\n"]
    for task, worker, label in REPEATED:
        files = {r: {s: _f(task, worker + ("" if r == 1 else f"-rep{r}"), s) for s in SEEDS} for r in (1, 2, 3)}
        if not all(files[r][s] and "T" in files[r][s]["arms"] for r in (1, 2, 3) for s in SEEDS):
            continue
        out += [f"\n### {label}\n", "| split | A net | A0 net | T rep1 | T rep2 | T rep3 | mean ± SD |", "|---|---|---|---|---|---|---|"]
        for s in SEEDS:
            b = files[1][s]["arms"]
            nets = [files[r][s]["arms"]["T"]["test"]["net"] for r in (1, 2, 3)]
            m = sum(nets) / 3
            sd = (sum((v - m) ** 2 for v in nets) / 2) ** 0.5
            out.append(f"| {s} | {b['A']['test']['net']} | {b['A0']['test']['net']} | {nets[0]} | {nets[1]} | {nets[2]} | {m:.1f} ± {sd:.1f} |")
        pooled = [sum(files[r][s]["arms"]["T"]["test"]["net"] for s in SEEDS) for r in (1, 2, 3)]
        m = sum(pooled) / 3
        sd = (sum((v - m) ** 2 for v in pooled) / 2) ** 0.5
        pa = sum(files[1][s]["arms"]["A"]["test"]["net"] for s in SEEDS)
        pa0 = sum(files[1][s]["arms"]["A0"]["test"]["net"] for s in SEEDS)
        out.append(f"| pooled | {pa} | {pa0} | {pooled[0]} | {pooled[1]} | {pooled[2]} | {m:.1f} ± {sd:.1f} |")
        out += ["", "| run | T right / wrong / esc | precision | Δnet vs A [95% CI] | wrong: T-only / A-only (p) | Δnet vs A0 [95% CI] | wrong: T-only / A0-only (p) |",
                "|---|---|---|---|---|---|---|"]
        for r in (1, 2, 3):
            t = _tot([x for s in SEEDS for x in files[r][s]["arms"]["T"]["results"]])
            pA = _pair([(files[r][s]["arms"]["T"]["results"], files[1][s]["arms"]["A"]["results"]) for s in SEEDS])
            p0 = _pair([(files[r][s]["arms"]["T"]["results"], files[1][s]["arms"]["A0"]["results"]) for s in SEEDS])
            out.append(f"| rep{r} | {t['right']} / {t['wrong']} / {t['esc']} | {t['prec']:.2f} | "
                       f"{pA['d']:+d} [{pA['lo']:+d}, {pA['hi']:+d}] | {pA['xw']} / {pA['bw']} (p={pA['pw']:.2g}) | "
                       f"{p0['d']:+d} [{p0['lo']:+d}, {p0['hi']:+d}] | {p0['xw']} / {p0['bw']} (p={p0['pw']:.2g}) |")
    return out


def rewriter_table() -> list[str]:
    out = ["\n## Rewriter cross-check (TeleLogs / Haiku, fixed format)\n",
           "net / wrong / precision per split; pooled over 3 splits with paired Δnet vs A. "
           "Sonnet rep1 used the Anthropic API, rep2-3 the same Sonnet 5.5 model on Azure Foundry.\n",
           "| rewriter | split 7 | split 11 | split 23 | pooled net / wrong / prec | Δnet vs A [95% CI] | wrong: T-only / A-only (p) |",
           "|---|---|---|---|---|---|---|"]
    base = {s: _f("rca", "haiku", s) for s in SEEDS}
    rows = [("A (no optimisation)", "haiku", "A"), ("Sonnet 5.5 rep1", "haiku", "T"), ("Sonnet 5.5 rep2", "haiku-rep2", "T"),
            ("Sonnet 5.5 rep3", "haiku-rep3", "T"), ("GPT-5", "haiku-opt5", "T"), ("Opus 5.5", "haiku-optopus", "T")]
    for label, w, arm in rows:
        ds = {s: _f("rca", w, s) for s in SEEDS}
        if not all(ds[s] and arm in ds[s]["arms"] for s in SEEDS):
            continue
        cells = []
        for s in SEEDS:
            t = _tot(ds[s]["arms"][arm]["results"])
            cells.append(f"{t['net']} / {t['wrong']} / {t['prec']:.2f}")
        t = _tot([x for s in SEEDS for x in ds[s]["arms"][arm]["results"]])
        if arm == "A":
            cmp_ = "— | —"
        else:
            p = _pair([(ds[s]["arms"][arm]["results"], base[s]["arms"]["A"]["results"]) for s in SEEDS])
            cmp_ = f"{p['d']:+d} [{p['lo']:+d}, {p['hi']:+d}] | {p['xw']} / {p['bw']} (p={p['pw']:.2g})"
        out.append(f"| {label} | {' | '.join(cells)} | {t['net']} / {t['wrong']} / {t['prec']:.2f} | {cmp_} |")
    return out


def expert_table() -> list[str]:
    out = ["\n## Expert baseline (AE: instruction written by the authors from the task spec only) vs Metis (T)\n",
           "Pooled over the splits where both exist. p = two-sided exact McNemar on wrong answers. "
           "**Holm family: the T-vs-AE wrong-answer tests in the rows of this table (8 settings).**\n",
           "| task / worker | splits | A net | AE net (prec) | T net (prec) | Δnet T−AE [95% CI] | wrong: T-only / AE-only (p) | right: T-only / AE-only (p) | p_Holm (wrong) |",
           "|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for (task, worker), splits in sorted(load().items()):
        have = [splits[s] for s in sorted(splits) if "AE" in splits[s]["arms"] and "T" in splits[s]["arms"]]
        if not have:
            continue
        p = _pair([(d["arms"]["T"]["results"], d["arms"]["AE"]["results"]) for d in have])
        a = _tot([x for d in have for x in d["arms"]["A"]["results"]])
        ae = _tot([x for d in have for x in d["arms"]["AE"]["results"]])
        t = _tot([x for d in have for x in d["arms"]["T"]["results"]])
        rows.append((f"{task} / {worker}", len(have), a, ae, t, p))
    adj = _holm([r[5]["pw"] for r in rows])
    for (name, n, a, ae, t, p), h in zip(rows, adj):
        out.append(f"| {name} | {n} | {a['net']} | {ae['net']} ({ae['prec']:.2f}) | {t['net']} ({t['prec']:.2f}) | "
                   f"{p['d']:+d} [{p['lo']:+d}, {p['hi']:+d}] | {p['xw']} / {p['bw']} (p={p['pw']:.2g}) | "
                   f"{p['xr']} / {p['br']} (p={p['pr']:.2g}) | {h:.2g} |")
    return out


def consistency_tables() -> list[str]:
    out = ["\n## Consistency (i): run-to-run, same instruction rerun on the same test cases (3 runs per case)\n",
           "same answer = identical normalised answer in all 3 runs; pass^1 = mean share right per run; "
           "pass^3 = share of cases right in all 3 runs; any-wrong = share of cases wrong in at least one run.\n",
           "| setting | arm | cases | same answer | pass^1 | pass^3 | any-wrong | net per run (sum of splits) |",
           "|---|---|---|---|---|---|---|---|"]
    for task, worker, label in CONSIST:
        ds = [_f(task, worker, s) for s in SEEDS]
        for arm in ("T", "TC"):
            if not all(d and arm in d["arms"] and len(d["arms"][arm].get("test_reruns", [])) >= 2 for d in ds):
                continue
            n = same = p3 = anyw = 0
            p1, nets = [], [0, 0, 0]
            for d in ds:
                runs = _runs(d["arms"][arm])[:3]
                for k, run in enumerate(runs):
                    nets[k] += _tot(run)["net"]
                    p1.append(_tot(run)["right"] / len(run))
                for rs in zip(*runs):
                    n += 1
                    same += len({_norm(r.get("answer", "")) for r in rs}) == 1
                    p3 += all(r["verdict"] is True for r in rs)
                    anyw += any(r["verdict"] is False for r in rs)
            out.append(f"| {label} | {arm} | {n} | {same / n:.0%} | {sum(p1) / len(p1):.2f} | {p3 / n:.2f} | "
                       f"{anyw / n:.2f} | {', '.join(map(str, nets))} |")

    out += ["\n## Consistency (ii): agree-or-escalate (POST-HOC analysis; 3× runtime cost)\n",
            "Three agents answer each case; the answer is kept only if all three give the same (non-escalate) answer "
            "(unanimous) or at least two do (2-of-3), otherwise the case is escalated. 'Optimiser repeats' = the three "
            "independently optimised instructions (rep1-3); 'reruns' = one instruction (rep1) run three times. "
            "Paired vs the single rep1 agent on the same cases.\n",
            "| setting | ensemble | right | wrong | esc | net | precision | Δnet vs single rep1 [95% CI] | wrong: ens-only / single-only (p) | verdict clashes |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for task, worker, label in REPEATED:
        files = {r: {s: _f(task, worker + ("" if r == 1 else f"-rep{r}"), s) for s in SEEDS} for r in (1, 2, 3)}
        if not all(files[r][s] and "T" in files[r][s]["arms"] for r in (1, 2, 3) for s in SEEDS):
            continue
        singles = [_tot([x for s in SEEDS for x in files[r][s]["arms"]["T"]["results"]]) for r in (1, 2, 3)]
        for r, t in zip((1, 2, 3), singles):
            out.append(f"| {label} | single agent rep{r} | {_row(t)} | — | — | — |")
        variants = [("optimiser repeats, unanimous", 3, "reps"), ("optimiser repeats, 2-of-3", 2, "reps")]
        if all("test_reruns" in files[1][s]["arms"]["T"] and len(files[1][s]["arms"]["T"]["test_reruns"]) >= 2 for s in SEEDS):
            variants += [("reruns of rep1, unanimous", 3, "rr"), ("reruns of rep1, 2-of-3", 2, "rr")]
        for name, need, kind in variants:
            ens, pairs, clashes = [], [], 0
            for s in SEEDS:
                single = files[1][s]["arms"]["T"]["results"]
                if kind == "reps":
                    ids = [x["id"] for x in single]
                    runs = [{x["id"]: x for x in files[r][s]["arms"]["T"]["results"]} for r in (1, 2, 3)]
                    runs = [[rr[i] for i in ids] for rr in runs]
                else:
                    runs = _runs(files[1][s]["arms"]["T"])[:3]
                e, odd = _agree(runs, need)
                clashes += odd
                ens += e
                pairs.append((e, single))
            t = _tot(ens)
            p = _pair(pairs)
            out.append(f"| {label} | {name} | {_row(t)} | {p['d']:+d} [{p['lo']:+d}, {p['hi']:+d}] | "
                       f"{p['xw']} / {p['bw']} (p={p['pw']:.2g}) | {clashes} |")

    out += ["\n## Consistency (iii): consistency-fitness arm TC vs T (negative/mixed result)\n",
            "TC = Metis with training fitness counting a case right only if 2 runs are both right (wrong if either is wrong). "
            "net / wrong of the single test run per split; Δnet paired on the same cases.\n",
            "| setting | split | T net / wrong / esc | TC net / wrong / esc | T train fitness | TC train fitness |", "|---|---|---|---|---|---|"]
    for task, worker, label in CONSIST:
        ds = [_f(task, worker, s) for s in SEEDS]
        if not all(d and "TC" in d["arms"] for d in ds):
            continue
        for s, d in zip(SEEDS, ds):
            T, TC = _tot(d["arms"]["T"]["results"]), _tot(d["arms"]["TC"]["results"])
            out.append(f"| {label} | {s} | {T['net']} / {T['wrong']} / {T['esc']} | {TC['net']} / {TC['wrong']} / {TC['esc']} | "
                       f"{d['arms']['T']['best_train'].get('fitness', float('nan')):.3f} | "
                       f"{d['arms']['TC']['best_train'].get('fitness', float('nan')):.3f} |")
        T = _tot([x for d in ds for x in d["arms"]["T"]["results"]])
        TC = _tot([x for d in ds for x in d["arms"]["TC"]["results"]])
        p = _pair([(d["arms"]["TC"]["results"], d["arms"]["T"]["results"]) for d in ds])
        out.append(f"| {label} | pooled | {T['net']} / {T['wrong']} / {T['esc']} | {TC['net']} / {TC['wrong']} / {TC['esc']} | "
                   f"Δnet TC−T {p['d']:+d} [{p['lo']:+d}, {p['hi']:+d}] | wrong TC-only / T-only {p['xw']} / {p['bw']} (p={p['pw']:.2g}) |")
    return out


def spend_table() -> list[str]:
    import collections
    import datetime as dt
    tot, day = collections.Counter(), collections.defaultdict(collections.Counter)
    led = LEDGER
    for line in led.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        tot[r["provider"]] += r["usd"]
        d = dt.datetime.fromtimestamp(r["ts"], dt.timezone(dt.timedelta(hours=5, minutes=30))).date().isoformat()
        day[d][r["provider"]] += r["usd"]
    provs = sorted(tot)
    out = ["\n## Spend (list price, from data/spend_ledger.jsonl; tau2 judge calls not included)\n",
           "| date (IST) | " + " | ".join(provs) + " | total |", "|---" * (len(provs) + 2) + "|"]
    for d in sorted(day):
        out.append(f"| {d} | " + " | ".join(f"{day[d][p]:.2f}" for p in provs) + f" | {sum(day[d].values()):.2f} |")
    out.append("| **all** | " + " | ".join(f"**{tot[p]:.2f}**" for p in provs) + f" | **{sum(tot.values()):.2f}** |")
    return out


# ---------------------------------------------------------------------------------------------------------
# Data-correction tables (1 Dec 2026, after an internal audit of the numbers and claims):
# main T-vs-A and T-vs-A0 tables with two-sided Holm, per-run reporting, distinct-case counts, case-clustered
# bootstrap, frontier T-vs-F tests, GEPA comparison with a stated rule, missing arms, and a JSON export.
# ---------------------------------------------------------------------------------------------------------

HEAD: dict = {}
MISSING_FILE = REPO / "data/results/MISSING_ARMS.json"
SINGLE = [("rca", "haiku", "TeleLogs / Haiku 5.5 (fixed format)"), ("rca", "gpt41mini-free", "TeleLogs / GPT-4.1-mini"),
          ("rca", "qwen3-free", "TeleLogs / Qwen3"), ("rca", "deepseek-free", "TeleLogs / DeepSeek-V3.2"),
          ("cnli", "haiku-free", "ContractNLI / Haiku 5.5"), ("cnli", "gpt41mini-free", "ContractNLI / GPT-4.1-mini"),
          ("cnli", "qwen3-free", "ContractNLI / Qwen3"), ("cnli", "deepseek-free", "ContractNLI / DeepSeek-V3.2"),
          ("medcalc", "haiku-free", "MedCalc / Haiku 5.5"), ("medcalc", "gpt41mini-free", "MedCalc / GPT-4.1-mini"),
          ("medcalc", "qwen3-free", "MedCalc / Qwen3"),
          ("vuln", "haiku-free", "CTI-Bench / Haiku 5.5"), ("vuln", "gpt41mini-free", "CTI-Bench / GPT-4.1-mini"),
          ("vuln", "qwen3-free", "CTI-Bench / Qwen3"), ("vuln", "deepseek-free", "CTI-Bench / DeepSeek-V3.2"),
          ("vuln", "kimi-free", "CTI-Bench / Kimi K2")]
TAU2 = ("tau2", "gpt41mini-free", "tau2-bench / GPT-4.1-mini")
REP_WORKERS = {("rca", "haiku"): ["haiku", "haiku-rep2", "haiku-rep3"],
               ("rca", "gpt41mini-free"): ["gpt41mini-free", "gpt41mini-free-rep2", "gpt41mini-free-rep3"],
               ("rca", "qwen3-free"): ["qwen3-free", "qwen3-free-rep2", "qwen3-free-rep3"],
               ("cnli", "qwen3-free"): ["qwen3-free", "qwen3-free-rep2", "qwen3-free-rep3"]}


def _seeds(task: str) -> tuple:
    return (7, 11) if task == "tau2" else SEEDS


def _missing() -> list[dict]:
    return json.loads(MISSING_FILE.read_text())["missing"] if MISSING_FILE.exists() else []


def _is_missing(task: str, worker: str, arm: str) -> bool:
    return any(m["task"] == task and m["worker"] == worker and m["arm"] in (arm, "*") for m in _missing())


def cmp_(task: str, xw: str, xa: str, bw: str, ba: str, clustered: bool = True) -> dict | None:
    """X = (worker label xw, arm xa) vs B = (bw, ba), on the splits where both exist."""
    pairs, used = [], []
    for s in _seeds(task):
        dx, db = _f(task, xw, s), _f(task, bw, s)
        if dx and db and xa in dx["arms"] and ba in db["arms"]:
            pairs.append((dx["arms"][xa]["results"], db["arms"][ba]["results"]))
            used.append(s)
    if not pairs:
        return None
    p = _pair(pairs, clustered)
    p["used"] = used
    return p


def _pj(p: dict) -> dict:
    """JSON view of a paired comparison."""
    keys = ("d", "lo", "hi", "clo", "chi", "xw", "bw", "pw", "xr", "br", "pr", "case_runs", "distinct", "used")
    out = {k: p[k] for k in keys if k in p}
    out["ci"] = [p["lo"], p["hi"]]
    if "clo" in p:
        out["ci_clustered"] = [p["clo"], p["chi"]]
    return out


def arm_tot(task: str, worker: str, arm: str, seeds=None) -> dict | None:
    res, used = [], []
    for s in seeds or _seeds(task):
        d = _f(task, worker, s)
        if d and arm in d["arms"]:
            res += d["arms"][arm]["results"]
            used.append(s)
    if not res:
        return None
    t = _tot(res)
    t.update(splits=used, api_errors=sum(r.get("stop") == "api_error" for r in res),
             rerun_of_error=sum(bool(r.get("rerun_of_error")) for r in res),
             answer_recovered=sum(bool(r.get("answer_recovered")) for r in res), prec=t["prec"],
             usd_per_1k=round(1000 * t["usd"] / t["n"], 3))
    t.pop("usd")
    return t


def _sd(v: list[float]) -> float:
    m = sum(v) / len(v)
    return (sum((x - m) ** 2 for x in v) / max(1, len(v) - 1)) ** 0.5


def distinct_table() -> list[str]:
    out = ["\n## Test-set overlap: case-runs vs distinct cases\n",
           "Each split draws its 120 test cases independently, so splits share cases. 'case-runs' = pooled evaluations "
           "(what Δnet and McNemar count); 'distinct' = distinct case ids. Within a split, train and test never overlap.\n",
           "| task | splits | case-runs | distinct cases | cases in 2 splits | cases in 3 splits |", "|---|---|---|---|---|---|"]
    dist = {}
    for task in ("rca", "cnli", "medcalc", "vuln", "tau2"):
        w = "gpt41mini-free"
        ids = [i for s in _seeds(task) if _f(task, w, s) for i in _f(task, w, s)["test"]]
        import collections
        c = collections.Counter(ids)
        dist[task] = {"case_runs": len(ids), "distinct": len(c), "in2": sum(v == 2 for v in c.values()),
                      "in3": sum(v == 3 for v in c.values())}
        out.append(f"| {task} | {len(_seeds(task))} | {len(ids)} | {len(c)} | {dist[task]['in2']} | {dist[task]['in3']} |")
    HEAD["distinct_cases"] = dist
    return out


def main_table(base: str) -> list[str]:
    """T (optimiser run 1) vs base on the 16 single-turn settings; two-sided Holm over these 16 tests."""
    fam = f"T-vs-{base} two-sided exact McNemar tests on wrong answers, one per single-turn setting (16 tests)"
    out = [f"\n## Main table: Metis (T) vs {base} on every setting\n",
           f"Δnet = T − {base}, pooled over the splits where both exist; CI = split-stratified paired bootstrap of the pooled "
           "sum (10,000 draws); [clustered] = sensitivity bootstrap resampling distinct case ids with all their split "
           "appearances. p = two-sided exact McNemar on wrong answers (escalations count as not wrong). "
           f"**Holm family: the {fam} in this table; τ²-bench is not in the family.** "
           "T runs = pooled T net of each independent optimisation run where repeats exist (rep1 is the primary, "
           "pre-specified run used for Δ and p). API err = rows still scored as escalation because of a provider error "
           "after the re-run.\n",
           f"| setting | splits | {base} net (prec) | T net (prec) | T runs rep1 / rep2 / rep3 (mean ± SD) | Δnet T−{base} [95% CI] | "
           f"[clustered CI] | wrong: T-only / {base}-only | p (2-sided) | p_Holm | case-runs / distinct | API err {base} / T |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for task, w, label in SINGLE + [TAU2]:
        p = cmp_(task, w, "T", w, base)
        if p is None:
            continue
        a, t = arm_tot(task, w, base, p["used"]), arm_tot(task, w, "T", p["used"])
        runs = None
        if (task, w) in REP_WORKERS:
            runs = [arm_tot(task, rw, "T", p["used"])["net"] for rw in REP_WORKERS[(task, w)]]
        rows.append((task, w, label, p, a, t, runs))
    fam_idx = [i for i, r in enumerate(rows) if r[0] != "tau2"]
    adj = dict(zip(fam_idx, _holm([rows[i][3]["pw"] for i in fam_idx])))
    js = {}
    for i, (task, w, label, p, a, t, runs) in enumerate(rows):
        h = adj.get(i)
        rs = (f"{' / '.join(map(str, runs))} ({sum(runs) / 3:.1f} ± {_sd(runs):.1f})" if runs else "—")
        out.append(f"| {label} | {len(p['used'])} | {a['net']} ({a['prec']:.2f}) | {t['net']} ({t['prec']:.2f}) | {rs} | "
                   f"{p['d']:+d} [{p['lo']:+d}, {p['hi']:+d}] | [{p['clo']:+d}, {p['chi']:+d}] | {p['xw']} / {p['bw']} | "
                   f"{p['pw']:.2g} | {'—' if h is None else f'{h:.2g}'} | {p['case_runs']} / {p['distinct']} | "
                   f"{a['api_errors']} / {t['api_errors']} |")
        js[label] = {"task": task, "worker": w, base: a, "T": t, "T_runs_net": runs,
                     "T_runs_mean_sd": [round(sum(runs) / 3, 2), round(_sd(runs), 2)] if runs else None,
                     "vs_base": _pj(p), "p_two_sided": p["pw"], "p_holm": h, "holm_family": fam if h is not None else None}
    sig = [l for l, v in js.items() if v["p_holm"] is not None and v["p_holm"] < 0.05]
    out.append(f"\nSignificant after Holm (p_Holm < 0.05): {len(sig)} of {len(fam_idx)}: {', '.join(sig)}.")
    HEAD[f"main_T_vs_{base}"] = {"holm_family": fam, "test": "two-sided exact McNemar on wrong answers", "rows": js,
                                 "significant_after_holm": sig}
    return out


def frontier_table() -> list[str]:
    out = ["\n## Frontier vs cheap+Metis (every setting with a frontier arm)\n",
           "F = frontier model with the unchanged generation-0 instruction. Δnet = T − F (positive = cheap+Metis beats "
           "the frontier model), paired; p = two-sided exact McNemar on wrong answers, unadjusted. Where T was optimised "
           "three times, each run is a row.\n",
           "| setting | frontier | T run | T net (prec) | F net (prec) | $/1k T | $/1k F | F cost × T | Δnet T−F [95% CI] | [clustered] | wrong: T-only / F-only (p) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    js = []
    for task, w, label in SINGLE:
        for farm in ("F", "F_opus55", "F_fable52"):
            fa = arm_tot(task, w, farm)
            if not fa:
                continue
            fmodel = _f(task, w, fa["splits"][0])["arms"][farm].get("model") or farm[2:]
            for k, rw in enumerate(REP_WORKERS.get((task, w), [w])):
                p = cmp_(task, rw, "T", w, farm)
                t = arm_tot(task, rw, "T", p["used"])
                f = arm_tot(task, w, farm, p["used"])
                out.append(f"| {label} | {fmodel} | rep{k + 1} | {t['net']} ({t['prec']:.2f}) | {f['net']} ({f['prec']:.2f}) | "
                           f"{t['usd_per_1k']:.2f} | {f['usd_per_1k']:.2f} | {f['usd_per_1k'] / max(1e-9, t['usd_per_1k']):.1f}x | "
                           f"{p['d']:+d} [{p['lo']:+d}, {p['hi']:+d}] | [{p['clo']:+d}, {p['chi']:+d}] | "
                           f"{p['xw']} / {p['bw']} (p={p['pw']:.2g}) |")
                js.append({"setting": label, "frontier": fmodel, "T_run": k + 1, "T": t, "F": f,
                           "F_cost_x_T": round(f["usd_per_1k"] / max(1e-9, t["usd_per_1k"]), 2), "T_minus_F": _pj(p)})
    rep1_gpt = [r for r in js if r["T_run"] == 1 and r["frontier"] in ("gpt5", "gpt41")]
    ge = [r for r in rep1_gpt if r["T_minus_F"]["d"] >= 0]
    sig_w = [r for r in rep1_gpt if r["T_minus_F"]["lo"] > 0]
    sig_l = [r for r in rep1_gpt if r["T_minus_F"]["hi"] < 0]
    out.append(f"\nGPT frontier arms (T rep1): T net ≥ F in {len(ge)} of {len(rep1_gpt)} settings; T significantly higher "
               f"(CI > 0) in {len(sig_w)}, F significantly higher (CI < 0) in {len(sig_l)}.")
    HEAD["frontier"] = {"rows": js, "gpt_rep1_summary": {"settings": len(rep1_gpt), "T_ge_F": len(ge),
                                                         "T_sig_better": [r["setting"] for r in sig_w],
                                                         "F_sig_better": [r["setting"] for r in sig_l]}}
    return out


GEPA_RULE = ("For each of the 16 single-turn settings, the candidate arms are A (unchanged instruction), T and TP "
             "(Metis), G (GEPA) and GT (GEPA's instruction further evolved by Metis), whichever exist in the setting. "
             "Primary rule: nets are summed over the COMMON splits, i.e. the splits in which every candidate arm exists "
             "(arms listed in MISSING_ARMS.json therefore shrink the split set rather than being compared on unequal "
             "splits). The best arm is the one with the highest net; exact ties share the win equally (fractional "
             "counts). Categories: unchanged = A; Metis = T, TP; GEPA = G; GEPA+Metis = GT (reported separately, and "
             "merged into Metis in the second count, as in draft 3). Excluded: AE, A0, F*, TC arms; the fixed-format "
             "TeleLogs Qwen3/DeepSeek settings (no T arm); τ²-bench (no GEPA arm). Pairwise T vs G: paired on every "
             "split where both exist; 'significant' = split-stratified 95% CI of Δnet excludes 0.")


def gepa_table() -> list[str]:
    import collections
    out = ["\n## Metis vs GEPA vs unchanged (stated rule)\n", "Rule: " + GEPA_RULE + "\n",
           "| setting | candidate arms | common splits | net on common splits | best arm | T vs G splits | Δnet G−T [95% CI] | [clustered] | wrong: G-only / T-only (p) | GT − T [95% CI] |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    cat = {"A": "unchanged", "T": "Metis", "TP": "Metis", "G": "GEPA", "GT": "GEPA+Metis"}
    win_sep, win_merged = collections.Counter(), collections.Counter()
    tg = collections.Counter()
    js = {}
    for task, w, label in SINGLE:
        cands = [a for a in ("A", "T", "TP", "G", "GT") if any(_f(task, w, s) and a in _f(task, w, s)["arms"] for s in SEEDS)]
        common = [s for s in SEEDS if _f(task, w, s) and all(a in _f(task, w, s)["arms"] for a in cands)]
        nets = {a: arm_tot(task, w, a, common)["net"] for a in cands} if common else {}
        best = [a for a in cands if nets and nets[a] == max(nets.values())]
        for a in best:
            win_sep[cat[a]] += 1 / len(best)
            win_merged["Metis" if cat[a] in ("Metis", "GEPA+Metis") else cat[a]] += 1 / len(best)
        p = cmp_(task, w, "G", w, "T")
        pgt = cmp_(task, w, "GT", w, "T")
        if p:
            tg["T higher" if p["d"] < 0 else ("G higher" if p["d"] > 0 else "tie")] += 1
            if p["lo"] > 0:
                tg["G significantly higher"] += 1
            if p["hi"] < 0:
                tg["T significantly higher"] += 1
        miss = any(_is_missing(task, w, a) for a in cands)
        out.append(f"| {label}{' †' if miss else ''} | {', '.join(cands)} | {', '.join(map(str, common))} | "
                   f"{', '.join(f'{a} {nets[a]}' for a in cands)} | {'/'.join(best)} | {', '.join(map(str, p['used'])) if p else '—'} | "
                   + (f"{p['d']:+d} [{p['lo']:+d}, {p['hi']:+d}] | [{p['clo']:+d}, {p['chi']:+d}] | {p['xw']} / {p['bw']} (p={p['pw']:.2g})"
                      if p else "— | — | —")
                   + (f" | {pgt['d']:+d} [{pgt['lo']:+d}, {pgt['hi']:+d}] |" if pgt else " | — |"))
        js[label] = {"candidates": cands, "common_splits": common, "nets_common": nets, "best": best,
                     "has_missing_arm": miss, "G_minus_T": _pj(p) if p else None, "GT_minus_T": _pj(pgt) if pgt else None}
    fmt = lambda c: ", ".join(f"{k} {v:g}" for k, v in sorted(c.items()))  # noqa: E731
    out.append(f"\n† = the setting has an arm listed in MISSING_ARMS.json.\n")
    out.append(f"Best-arm count, {len(SINGLE)} settings (GT separate): {fmt(win_sep)}.  ")
    out.append(f"Best-arm count (GT merged into Metis): {fmt(win_merged)}.  ")
    out.append(f"Pairwise T vs G ({sum(tg[k] for k in ('T higher', 'G higher', 'tie'))} settings): {fmt(tg)}.")
    HEAD["gepa"] = {"rule": GEPA_RULE, "rows": js, "best_arm_counts_GT_separate": dict(win_sep),
                    "best_arm_counts_GT_as_Metis": dict(win_merged), "T_vs_G_counts": dict(tg)}
    return out


def corrections_table() -> list[str]:
    """Residual API errors, re-run rows and recovered answers per setting/arm (1 Dec data correction)."""
    import collections
    out = ["\n## Data corrections (1 Dec 2026): re-run API errors, recovered answers, residual errors\n",
           "rerun = rows that had failed with a provider error and were re-run with the same worker, instruction and "
           "case (re-run script not released: it calls the providers); recovered = empty answers recovered from the stored "
           "reply by one uniform rule (described in README.md); residual = rows still scored as escalation because "
           "of a provider error. All live result files, all arms.\n",
           "| file | arm | rerun | recovered | residual API errors |", "|---|---|---|---|---|"]
    tot = collections.Counter()
    rows = []
    for f in sorted(glob.glob(str(RES / "*_seed*.json"))):
        d = _CACHE.get(Path(f)) or json.loads(Path(f).read_text())
        for arm, v in d["arms"].items():
            rs = v.get("results", [])
            c = (sum(bool(r.get("rerun_of_error")) for r in rs), sum(bool(r.get("answer_recovered")) for r in rs),
                 sum(r.get("stop") == "api_error" for r in rs))
            if any(c):
                rows.append({"file": Path(f).stem, "arm": arm, "rerun": c[0], "recovered": c[1], "residual": c[2]})
                out.append(f"| {Path(f).stem} | {arm} | {c[0]} | {c[1]} | {c[2]} |")
                tot["rerun"] += c[0]; tot["recovered"] += c[1]; tot["residual"] += c[2]
    out.append(f"| **all** | | **{tot['rerun']}** | **{tot['recovered']}** | **{tot['residual']}** |")
    out += ["\n### Missing arms (data/results/MISSING_ARMS.json; not run)\n", "| setting | arm | splits | reason |",
            "|---|---|---|---|"] + [f"| {m['setting']} | {m['arm']} | {', '.join(map(str, m['splits']))} | {m['reason']} |"
                                     for m in _missing()]
    HEAD["corrections"] = {"rows": rows, "totals": dict(tot), "missing_arms": _missing()}
    return out


def spend_totals() -> None:
    import collections
    tot = collections.Counter()
    for line in LEDGER.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            tot[r["provider"]] += r["usd"]
    HEAD["spend_usd"] = {k: round(v, 2) for k, v in tot.items()} | {"total": round(sum(tot.values()), 2)}


def repeats_json() -> None:
    js = {}
    for task, worker, label in REPEATED:
        reps = REP_WORKERS[(task, worker)]
        if not all(_f(task, rw, s) and "T" in _f(task, rw, s)["arms"] for rw in reps for s in SEEDS):
            continue
        nets = [arm_tot(task, rw, "T")["net"] for rw in reps]
        js[label] = {"T_net_per_run": nets, "mean": round(sum(nets) / 3, 2), "sd": round(_sd(nets), 2),
                     "per_split": {s: [_tot(_f(task, rw, s)["arms"]["T"]["results"])["net"] for rw in reps] for s in SEEDS},
                     "vs_A": [_pj(cmp_(task, rw, "T", worker, "A")) for rw in reps],
                     "vs_A0": [_pj(cmp_(task, rw, "T", worker, "A0")) for rw in reps]}
    HEAD["repeats"] = js


def expert_json() -> None:
    js = {}
    for task, w, label in SINGLE:
        p = cmp_(task, w, "T", w, "AE")
        if p:
            js[label] = {"AE": arm_tot(task, w, "AE", p["used"]), "T": arm_tot(task, w, "T", p["used"]), "T_minus_AE": _pj(p)}
    adj = _holm([v["T_minus_AE"]["pw"] for v in js.values()])
    for v, h in zip(js.values(), adj):
        v["p_holm"] = h
    HEAD["expert"] = {"holm_family": f"T vs AE, {len(js)} settings (two-sided exact McNemar on wrong answers)", "rows": js}


def extra_tables() -> str:
    repeats_json()
    expert_json()
    spend_totals()
    return "\n".join(corrections_table() + distinct_table() + main_table("A") + main_table("A0") + frontier_table()
                     + gepa_table() + cost_table() + repeats_table() + rewriter_table() + expert_table()
                     + consistency_tables() + spend_table())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--md", type=Path, default=REPO / "outputs/TABLES.md")
    ap.add_argument("--res", type=Path, default=RES, help="results directory (e.g. the pre-correction snapshot)")
    ap.add_argument("--json", type=Path, default=REPO / "outputs/headline_numbers.json",
                    help="compact JSON of every headline number")
    args = ap.parse_args()
    RES = args.res.resolve()
    os.makedirs(args.md.parent, exist_ok=True)
    text = build(args.md)
    HEAD["_meta"] = {"generated_by": "scripts/paper_tables.py", "results_dir": str(RES.relative_to(REPO)),
                     "scoring": "+1 right, -1 wrong, 0 escalated (API errors left after re-run also 0); net = right - wrong",
                     "bootstrap": "paired percentile bootstrap of the pooled sum, 10,000 draws, numpy seed 0; primary CI "
                                  "resamples cases within each split; 'ci_clustered' resamples distinct case ids carrying "
                                  "all their split appearances",
                     "mcnemar": "exact, two-sided, on wrong answers (x-only vs b-only; escalation = not wrong)",
                     "keys": "d = Δnet (X - B), xw/bw = wrong only under X / only under B, pw = p two-sided (wrong), "
                             "xr/br/pr = same for right answers"}
    args.json.write_text(json.dumps(HEAD, indent=1, default=str))
    print(f"wrote {args.md} and {args.json}")