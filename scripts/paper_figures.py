"""Figures for the Metis paper (draft 5), generated from the corrected results.

Inputs (read-only):
  outputs/headline_numbers.json   (written by paper_tables.py)
  data/results/*_seed*.json       (per-case verdicts, for the wrong-answer CIs)
  outputs/posthoc_numbers.json    (written by paper_posthoc.py: the post-hoc cascade points)
Outputs (vector PDF):
  outputs/figures/fig_cost_net.pdf
  outputs/figures/fig_wrong.pdf
  outputs/figures/fig_repeats.pdf
It also prints the Holm-adjusted p-values used in two table captions of main.tex
(frontier table: 25 tests; optimiser-repeat table: 24 tests).

Run: python scripts/paper_figures.py   (needs matplotlib, numpy)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HEAD = ROOT / "outputs/headline_numbers.json"
POSTHOC = ROOT / "outputs/posthoc_numbers.json"
RES = ROOT / "data/results"
OUT = ROOT / "outputs/figures"
SPLITS = (7, 11, 23)

# Greys plus one accent (Metis).
ACCENT = "#c0392b"
DARK, MID, LIGHT = "#222222", "#777777", "#bbbbbb"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "lines.linewidth": 0.9,
})


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    m = len(ps)
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


# ----------------------------------------------------------------------------- figure 1
def fig_cost(h: dict, ph: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
    for ax, key, title, pkey in zip(axes, ["TeleLogs / Haiku 5.5 (fixed format)", "ContractNLI / Qwen3 (free format)"],
                                    ["TeleLogs root cause (cheap worker: Claude Haiku 5.5)",
                                     "ContractNLI (cheap worker: Qwen3-235B)"],
                                    ["TeleLogs, Claude Haiku 5.5", None]):
        arms = h["cost_headline"][key]
        if pkey:   # post-hoc cascade: Metis escalations answered by Opus 5.5 (open circles, run number right)
            cx = []
            for k in (1, 2, 3):
                v = ph["sweep_cascade"][pkey]["arms"][f"Cascade: T run {k} → Opus"]
                x, y = v["usd_per_1k"], v["right"] - v["wrong"]
                cx.append((x, y))
                ax.plot(x, y, "o", color=ACCENT, mfc="white", ms=5, zorder=3)
                ax.annotate(str(k), (x, y), xytext=(4, 1), textcoords="offset points", fontsize=6, color=ACCENT)
            x, y = max(cx)
            ax.annotate("Metis + Opus cascade\n(post hoc), runs 1-3", (x, y), xytext=(2, 8), textcoords="offset points",
                        fontsize=6.2, color=ACCENT, ha="center")
        tpts = []
        for name, v in arms.items():
            x, y = v["usd_per_1k"], v["net"]
            if name.startswith("T "):
                run = name.split()[-1]
                tpts.append((x, y))
                ax.plot(x, y, "o", color=ACCENT, ms=5, zorder=3)
                ax.annotate(run[-1], (x, y), xytext=(4, 0) if run == "rep3" else (-4, 0),
                            ha="left" if run == "rep3" else "right", va="center",
                            textcoords="offset points", fontsize=6, color=ACCENT)
            elif name.startswith("A "):
                ax.plot(x, y, "s", color=MID, ms=4.5)
                ax.annotate("unchanged (A)", (x, y), xytext=(5, -3), textcoords="offset points", fontsize=6.5)
            elif name.startswith("AE"):
                ax.plot(x, y, "D", color=MID, ms=4, mfc="white")
                ax.annotate("author-written (AW)", (x, y), xytext=(5, -3), textcoords="offset points", fontsize=6.5)
            else:
                label = name.split("(")[0].replace("F ", "").strip()
                ax.plot(x, y, "^", color=DARK, ms=5)
                ax.annotate(label, (x, y), xytext=(-4, 5), textcoords="offset points", fontsize=6.5, ha="right")
        x, y = min(tpts, key=lambda t: t[1])
        ax.annotate("Metis, runs 1-3", (x, y), xytext=(0, -11), ha="center", textcoords="offset points",
                    fontsize=6.2, color=ACCENT)
        ax.set_xscale("log")
        ax.set_xlim(0.7, 150)
        ax.set_xlabel("agent cost, US\\$ per 1,000 cases (log scale)".replace("\\$", "$"))
        ax.set_title(title, fontsize=8)
        ax.grid(True, which="major", color="#eeeeee", lw=0.5)
    axes[0].set_ylabel("net on 360 held-out case-runs")
    axes[0].set_ylim(80, 340)   # always-escalate (net 0) lies below both ranges
    axes[1].set_ylim(160, 265)
    fig.tight_layout()
    fig.savefig(OUT / "fig_cost_net.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- figure 2
def _wrong_vec(fname: str, arm: str) -> dict[int, np.ndarray]:
    out = {}
    for s in SPLITS:
        d = json.loads((RES / f"{fname}_seed{s}.json").read_text())
        res = sorted(d["arms"][arm]["results"], key=lambda r: str(r["id"]))
        out[s] = np.array([1 if r["verdict"] is False else 0 for r in res])
    return out


def _boot_sum(vecs: dict[int, np.ndarray], rng: np.random.Generator, n: int = 10000) -> tuple[float, float]:
    tot = np.zeros(n)
    for v in vecs.values():
        idx = rng.integers(0, len(v), size=(n, len(v)))
        tot += v[idx].sum(axis=1)
    return float(np.percentile(tot, 2.5)), float(np.percentile(tot, 97.5))


def _esc_count(fname: str, arm: str) -> int:
    n = 0
    for s in SPLITS:
        d = json.loads((RES / f"{fname}_seed{s}.json").read_text())
        n += sum(1 for r in d["arms"][arm]["results"] if r["verdict"] is None)
    return n


def fig_wrong() -> None:
    settings = [  # label, base file, repeat files for T rep2/rep3
        ("TeleLogs\nHaiku 5.5", "rca_haiku", ["rca_haiku-rep2", "rca_haiku-rep3"]),
        ("TeleLogs\nGPT-4.1-mini", "rca_gpt41mini-free", ["rca_gpt41mini-free-rep2", "rca_gpt41mini-free-rep3"]),
        ("TeleLogs\nQwen3", "rca_qwen3-free", ["rca_qwen3-free-rep2", "rca_qwen3-free-rep3"]),
        ("ContractNLI\nQwen3", "cnli_qwen3-free", ["cnli_qwen3-free-rep2", "cnli_qwen3-free-rep3"]),
    ]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    width = 0.15
    for i, (label, base, reps) in enumerate(settings):
        series = [("A", base, "A", MID, "s"), ("A0", base, "A0", LIGHT, "s"), ("rep1", base, "T", ACCENT, "o"),
                  ("rep2", reps[0], "T", ACCENT, "o"), ("rep3", reps[1], "T", ACCENT, "o")]
        for j, (name, f, arm, col, mk) in enumerate(series):
            v = _wrong_vec(f, arm)
            tot = sum(int(x.sum()) for x in v.values())
            lo, hi = _boot_sum(v, rng)
            x = i + (j - 2) * width
            ax.errorbar(x, tot, yerr=[[tot - lo], [hi - tot]], fmt=mk, color=col, ms=4, capsize=1.5, lw=0.8,
                        mfc=col if name != "A0" else "white", mec=col if name != "A0" else MID)
            ax.annotate({"A": "A", "A0": "A0", "rep1": "T1", "rep2": "T2", "rep3": "T3"}[name], (x, hi),
                        xytext=(0, 2), textcoords="offset points", ha="center", fontsize=5.5)
            esc = _esc_count(f, arm)   # escalations: grey crosses on the same axis (count of 360)
            ax.plot(x + 0.05, esc, "x", color=MID, ms=3.5, mew=0.8)
    ax.set_xticks(range(len(settings)))
    ax.set_xticklabels([s[0] for s in settings])
    ax.set_ylabel("wrong answers (of 360)")
    ax.set_ylim(0, 335)
    ax.grid(True, axis="y", color="#eeeeee", lw=0.5)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="s", color=MID, ls="", label="A: unchanged instruction"),
                       Line2D([], [], marker="s", color=MID, mfc="white", ls="", label="A0: role paragraph only"),
                       Line2D([], [], marker="o", color=ACCENT, ls="", label="T: Metis, optimisation runs 1-3"),
                       Line2D([], [], marker="x", color=MID, ls="", label="escalated cases (same arm)")],
              loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_wrong.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- figure 3
def fig_repeats(h: dict) -> None:
    rep = h["repeats"]
    names = [("TeleLogs / Haiku (Sonnet 5.5 rewriter)", "TeleLogs, Haiku 5.5", "TeleLogs / Haiku 5.5 (fixed format)"),
             ("TeleLogs / GPT-4.1-mini", "TeleLogs, GPT-4.1-mini", "TeleLogs / GPT-4.1-mini"),
             ("TeleLogs / Qwen3", "TeleLogs, Qwen3", "TeleLogs / Qwen3"),
             ("ContractNLI / Qwen3", "ContractNLI, Qwen3", "ContractNLI / Qwen3")]
    fig, axes = plt.subplots(1, 4, figsize=(6.6, 2.3))
    for ax, (key, title, mkey) in zip(axes, names):
        r = rep[key]
        a = h["main_T_vs_A"]["rows"][mkey]["A"]["net"]
        a0 = h["main_T_vs_A0"]["rows"][mkey]["A0"]["net"]
        ax.axhline(a, color=MID, lw=0.9, ls="-")
        ax.axhline(a0, color=MID, lw=0.9, ls=":")
        if a == a0:
            ax.text(3.75, a, "A = A0", va="bottom", ha="right", fontsize=6.5, color=MID)
        else:
            ax.text(3.75, a, "A", va="bottom", ha="right", fontsize=6.5, color=MID)
            ax.text(3.75, a0, "A0", va="bottom", ha="right", fontsize=6.5, color=MID)
        nets = r["T_net_per_run"]
        for k, (net, vs) in enumerate(zip(nets, r["vs_A"])):
            # error bar: the 95% CI of the paired difference T - A, drawn around T's net
            lo, hi = a + vs["lo"], a + vs["hi"]
            ax.errorbar(k + 1, net, yerr=[[net - lo], [hi - net]], fmt="o", color=ACCENT, ms=4, capsize=2, lw=0.8)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["run 1", "run 2", "run 3"])
        ax.set_xlim(0.5, 3.8)
        ax.set_title(title, fontsize=7.5)
        ax.grid(True, axis="y", color="#eeeeee", lw=0.5)
        lo_all = min(a, a0, *(a + v["lo"] for v in r["vs_A"]))
        hi_all = max(a, a0, *(a + v["hi"] for v in r["vs_A"]))
        pad = 0.08 * (hi_all - lo_all)
        ax.set_ylim(lo_all - pad, hi_all + pad)
    axes[0].set_ylabel("net (360 case-runs)")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(OUT / "fig_repeats.pdf")
    plt.close(fig)


def print_holm(h: dict) -> None:
    rows = h["frontier"]["rows"]
    adj = holm([r["T_minus_F"]["pw"] for r in rows])
    print("Frontier table, Holm over", len(rows), "two-sided wrong-answer tests:")
    for r, a in zip(rows, adj):
        print(f"  {r['setting']:40s} {r['frontier']:8s} rep{r['T_run']}  p={r['T_minus_F']['pw']:.2g}  p_Holm={a:.2g}")
    ps, lab = [], []
    for k, r in h["repeats"].items():
        for i, v in enumerate(r["vs_A"]):
            ps.append(v["pw"]); lab.append(f"{k} rep{i+1} vs A")
        for i, v in enumerate(r["vs_A0"]):
            ps.append(v["pw"]); lab.append(f"{k} rep{i+1} vs A0")
    adj = holm(ps)
    print("Repeats table, Holm over", len(ps), "two-sided wrong-answer tests:")
    for l, p, a in zip(lab, ps, adj):
        print(f"  {l:55s} p={p:.2g}  p_Holm={a:.2g}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    h = json.loads(HEAD.read_text())
    ph = json.loads(POSTHOC.read_text())
    fig_cost(h, ph)
    fig_wrong()
    fig_repeats(h)
    print_holm(h)


if __name__ == "__main__":
    main()
