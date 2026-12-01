"""Fetch the public benchmark datasets and join them to the case ids used in the paper.

This release ships case ids only (data/splits/, data/results/), never case inputs. This script downloads each
dataset from its public source into data/external/raw/ (skipped when the file is already there), checks that
every released id resolves, and writes data/external/cases_<task>.jsonl with one case per line (the inputs
scripts/tasks.py needs). Standard library only.

    python scripts/join_datasets.py                 # all tasks
    python scripts/join_datasets.py --task cnli     # one task
    python scripts/join_datasets.py --all-ids       # every case of each dataset, not only the ids in the splits

Case ids
  rca      tl<i>       i = 0-based row of telelogs_test.json (emolero/telelogs, a multiple-choice export of the
                       netop/TeleLogs test set); gold = C<answer+1>
  vuln     cve<i>      i = 0-based row of cti-rcm.tsv (AI4Sec/cti-bench); gold = GT column
  cnli     <split>-<document id>-<hypothesis id>   ContractNLI v1 train.json / test.json; gold = annotation choice
  medcalc  mc-<split>-<Row Number>                 MedCalc-Bench v1.2 train/test CSV; gold = Ground Truth Answer
  tau2     <domain>:<task id>                      tau2-bench airline/retail tasks.json at commit 768f3d8
Licences: see README.md. The downloaded files keep their own licences and are not part of this repository.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/external/raw"
OUT = ROOT / "data/external"

HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{file}"
SOURCES = {
    "telelogs_test.json": HF.format(repo="emolero/telelogs", rev="5756dc0d5105e579b6be0eec123af3bd2dcf6457",
                                    file="telelogs_test.json"),
    "cti-rcm.tsv": HF.format(repo="AI4Sec/cti-bench", rev="9237e1636ee3e168fbe5ebdcc1c571de0525e568", file="cti-rcm.tsv"),
    "medcalc_train.csv": HF.format(repo="ncbi/MedCalc-Bench-v1.2", rev="915b1aad1fd2aa67790f369658cc365dfd440e90",
                                   file="train_data_11_18_final.csv"),
    "medcalc_test.csv": HF.format(repo="ncbi/MedCalc-Bench-v1.2", rev="915b1aad1fd2aa67790f369658cc365dfd440e90",
                                  file="test_data_11_18_final.csv"),
    "contract-nli.zip": "https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip",
    "tau2_airline_tasks.json": "https://raw.githubusercontent.com/sierra-research/tau2-bench/"
                               "768f3d8fe8528b4f32a5096f9ed008ae50f48ead/data/tau2/domains/airline/tasks.json",
    "tau2_retail_tasks.json": "https://raw.githubusercontent.com/sierra-research/tau2-bench/"
                              "768f3d8fe8528b4f32a5096f9ed008ae50f48ead/data/tau2/domains/retail/tasks.json",
}
NEEDS = {"rca": ["telelogs_test.json"], "vuln": ["cti-rcm.tsv"], "medcalc": ["medcalc_train.csv", "medcalc_test.csv"],
         "cnli": ["contract-nli.zip"], "tau2": ["tau2_airline_tasks.json", "tau2_retail_tasks.json"]}


def fetch(name: str) -> Path:
    p = RAW / name
    if not p.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        print(f"downloading {SOURCES[name]}")
        req = urllib.request.Request(SOURCES[name], headers={"User-Agent": "metis-eval-join"})
        resp = urllib.request.urlopen(req, timeout=300)
        try:
            p.write_bytes(resp.read())
        finally:
            resp.close()
    return p


def load_rca() -> dict[str, dict]:
    rows = json.loads(fetch("telelogs_test.json").read_text())
    return {f"tl{i}": {"id": f"tl{i}", "question": r["question"], "choices": r["choices"],
                       "gold": f"C{int(r['answer']) + 1}"} for i, r in enumerate(rows)}


def load_vuln() -> dict[str, dict]:
    rows = list(csv.DictReader(io.StringIO(fetch("cti-rcm.tsv").read_text(encoding="utf-8")), delimiter="\t"))
    return {f"cve{i}": {"id": f"cve{i}", "question": r["Description"], "gold": r["GT"].strip().upper(), "url": r["URL"]}
            for i, r in enumerate(rows)}


def load_cnli() -> dict[str, dict]:
    gold = {"Entailment": "ENTAILED", "Contradiction": "CONTRADICTED", "NotMentioned": "NOT_MENTIONED"}
    out = {}
    with zipfile.ZipFile(fetch("contract-nli.zip")) as z:
        for split in ("train", "test"):
            name = next(n for n in z.namelist() if n.endswith(f"/{split}.json"))
            d = json.loads(z.read(name))
            for doc in d["documents"]:
                for hid, ann in doc["annotation_sets"][0]["annotations"].items():
                    i = f"{split}-{doc['id']}-{hid}"
                    out[i] = {"id": i, "doc": doc["text"], "question": d["labels"][hid]["hypothesis"],
                              "gold": gold[ann["choice"]]}
    return out


def load_medcalc() -> dict[str, dict]:
    csv.field_size_limit(10 ** 9)
    out = {}
    for split in ("train", "test"):
        with fetch(f"medcalc_{split}.csv").open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                i = f"mc-{split}-{r['Row Number']}"
                out[i] = {"id": i, "question": r["Question"], "note": r["Patient Note"], "calc": r["Calculator ID"],
                          "otype": r["Output Type"], "gold": r["Ground Truth Answer"], "lo": r["Lower Limit"],
                          "hi": r["Upper Limit"], "calculator": r["Calculator Name"]}
    return out


def load_tau2() -> dict[str, dict]:
    out = {}
    for dom in ("airline", "retail"):
        for t in json.loads(fetch(f"tau2_{dom}_tasks.json").read_text()):
            i = f"{dom}:{t['id']}"
            out[i] = {"id": i, "domain": dom, "task_id": str(t["id"]), "gold": "PASS"}
    return out


LOADERS = {"rca": load_rca, "vuln": load_vuln, "cnli": load_cnli, "medcalc": load_medcalc, "tau2": load_tau2}


def released_ids(task: str) -> list[str]:
    ids: list[str] = []
    for p in sorted((ROOT / "data/splits").glob(f"{task}_seed*.json")):
        sp = json.loads(p.read_text())
        ids += [i for i in sp["train"] + sp["test"] if i not in ids]
    return ids


def check_gold(task: str, cases: dict[str, dict]) -> int:
    """Released gold labels must equal the dataset's gold for every released result row."""
    bad = 0
    for p in sorted((ROOT / "data/results").glob(f"{task}_*_seed*.json")):
        for arm in json.loads(p.read_text())["arms"].values():
            for r in arm["results"]:
                bad += str(cases[r["id"]]["gold"]) != str(r["gold"])
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=list(LOADERS), action="append")
    ap.add_argument("--all-ids", action="store_true", help="write every case of the dataset")
    a = ap.parse_args()
    for task in a.task or list(LOADERS):
        cases = LOADERS[task]()
        ids = list(cases) if a.all_ids else released_ids(task)
        missing = [i for i in ids if i not in cases]
        if missing:
            raise SystemExit(f"{task}: {len(missing)} released ids not found in the dataset, e.g. {missing[:3]}")
        OUT.mkdir(parents=True, exist_ok=True)
        with open(OUT / f"cases_{task}.jsonl", "w") as w:
            for i in ids:
                w.write(json.dumps(cases[i]) + "\n")
        print(f"{task}: {len(ids)} cases -> {OUT / f'cases_{task}.jsonl'}; gold mismatches vs released rows: "
              f"{check_gold(task, cases)}")


if __name__ == "__main__":
    main()
