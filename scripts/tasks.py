"""Task definitions used in the paper: case ids, how a case is shown to the agent, the reply format, how the
answer is read from the reply, and how an answer is scored (right / wrong / escalated).

Scoring: +1 right, -1 wrong, 0 escalated (an empty answer, ESCALATE or UNKNOWN is an escalation; a row that
still failed with a provider error after the re-run is also scored 0). net = right - wrong.

The agent's system prompt is the arm's instruction (instructions/<task>/<arm>.txt for A, A0 and AW); the user
message is `user_message(task, case, fmt)`. Settings whose worker label ends in "-free" used fmt="free", the
others fmt="fixed". This module needs the case inputs, which are not in this release: build them with
scripts/join_datasets.py. tau2-bench cases are full multi-turn simulations run with the tau2-bench harness
(see README.md), so only `verdict` applies to them here.
"""
from __future__ import annotations

import json
import re
from typing import Optional

ANSWER_DESC = {
    "rca": "C1..C8 or ESCALATE",
    "vuln": "a CWE id like CWE-79, or ESCALATE",
    "cnli": "ENTAILED, CONTRADICTED, NOT_MENTIONED or ESCALATE",
    "medcalc": "a number (for weeks+days answers: '<w> weeks <d> days'; for dates: MM/DD/YYYY), or ESCALATE",
    "tau2": "n/a (conversation)",
}


def render_case(task: str, q: dict) -> str:
    if task == "rca":
        opts = "\n".join(f"C{i + 1}: {c}" for i, c in enumerate(q["choices"]))
        return f"{q['question']}\n\nPossible root causes:\n{opts}"
    if task == "vuln":
        return f"CVE description: {q['question']}"
    if task == "cnli":
        return f"Hypothesis: {q['question']}\n\nAgreement:\n{q['doc']}"
    if task == "medcalc":
        return f"Patient note:\n{q['note']}\n\nQuestion: {q['question']}"
    raise ValueError(f"no single-turn rendering for task {task}")


def user_message(task: str, q: dict, fmt: str) -> str:
    if fmt == "free":
        return (render_case(task, q) + "\n\nWork in whatever way your instructions call for. End your "
                "reply with ONE final line of JSON only: "
                f'{{"answer": "<{ANSWER_DESC[task]}>", "reasoning": "<one line>"}}')
    return (render_case(task, q) + "\n\nReply with JSON only: "
            f'{{"answer": "<{ANSWER_DESC[task]}>", "reasoning": "<two or three lines>"}}')


def extract_answer(text: str) -> str:
    """The answer field of the last JSON object in the reply that has an "answer" key ("" if none)."""
    last = re.findall(r'\{[^{}]*"answer"[^{}]*\}', text)
    m = re.search(re.escape(last[-1]), text) if last else re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return str(json.loads(m.group()).get("answer", ""))
        except ValueError:
            pass
    return ""


def _esc(a: str) -> bool:
    a = (a or "").strip().upper()
    return not a or a.startswith("ESCALATE") or a.startswith("UNKNOWN")


def verdict(task: str, answer: str, q: dict) -> Optional[bool]:
    """True = right, False = wrong, None = escalated. q needs "gold"; MedCalc also needs "lo", "hi", "otype"."""
    if task == "tau2":
        return None if not answer else answer == "PASS"
    if _esc(answer):
        return None
    a = answer.strip()
    if task == "rca":
        m = re.search(r"C\s*([1-8])", a.upper())
        return bool(m) and f"C{m.group(1)}" == q["gold"]
    if task == "vuln":
        m = re.search(r"CWE-?\s*(\d+)", a.upper())
        return bool(m) and f"CWE-{m.group(1)}" == q["gold"]
    if task == "cnli":
        a = a.upper().replace(" ", "_")
        if "NOT_MENTION" in a or a.startswith("NOT") or "NEUTRAL" in a:
            g = "NOT_MENTIONED"
        elif "CONTRADICT" in a:
            g = "CONTRADICTED"
        elif "ENTAIL" in a:
            g = "ENTAILED"
        else:
            return False
        return g == q["gold"]
    if task == "medcalc":
        if "weeks" in q["gold"]:
            g = [int(x) for x in re.findall(r"\d+", q["gold"])]
            w = re.search(r"(\d+)\s*w", a, re.I)
            d = re.search(r"(\d+)\s*d", a, re.I)
            return bool(w and d) and [int(w.group(1)), int(d.group(1))] == g
        if q["otype"] == "date":
            m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", a)
            gm = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", q["gold"])
            return bool(m) and [int(x) for x in m.groups()] == [int(x) for x in gm.groups()]
        m = re.search(r"-?\d+(?:\.\d+)?(?:[eE]-?\d+)?", a.replace(",", ""))
        if not m:
            return False
        v = float(m.group(0))
        return float(q["lo"]) - 1e-9 <= v <= float(q["hi"]) + 1e-9   # integer scores (incl. half points): lo == hi
    raise ValueError(task)
