#!/usr/bin/env python
"""C9 (FR-S9.3): check candidate Study 2 datasets on the run host before registering them.

For every dataset, from the Hugging Face Hub API and the dataset viewer (no download of the data):
the current revision of ``main`` and of ``refs/convert/parquet``, the licence and gating, the
configs and splits with their sizes, the column types, and the first rows.  The output is a JSON
report; pinning a revision in ``configs/datasets/curriculum.yaml`` is a separate, recorded step.

Standard library only, so it runs before the project environment exists:

    python3 scripts/verify_tasks.py --out results/task_verification.json
    python3 scripts/verify_tasks.py --dataset fancyzhx/ag_news --config default
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from typing import Any

HUB = "https://huggingface.co/api/datasets/"
VIEWER = "https://datasets-server.huggingface.co/"

#: Study 2 candidates (docs/rineng_revision_plan.md §6.1): (task id, dataset, config or None).
CANDIDATES = [
    ("topic", "fancyzhx/ag_news", None),
    ("yelp", "fancyzhx/yelp_polarity", None),
    ("rotten", "cornell-movie-review-data/rotten_tomatoes", None),
    ("adv_qa", "UCLNLP/adversarial_qa", "adversarialQA"),
    ("billsum", "FiscalNote/billsum", None),          # replaced multi_news (configs/datasets/study2_tasks.yaml)
    ("fewnerd", "DFKI-SLT/few-nerd", "supervised"),   # replaced wnut17
    ("irony", "cardiffnlp/tweet_eval", "irony"),
    ("hate", "cardiffnlp/tweet_eval", "hate"),
    ("squad_v2", "rajpurkar/squad_v2", None),
    ("dbpedia", "fancyzhx/dbpedia_14", None),
    ("gsm8k", "openai/gsm8k", "main"),
    ("nli", "stanfordnlp/snli", None),
    ("boolq", "google/boolq", None),
]


def _get(url: str, timeout: float = 30.0) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": "dataset-check/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _try(url: str) -> tuple[Any, str | None]:
    try:
        return _get(url), None
    except Exception as exc:  # recorded, never masked
        return None, f"{type(exc).__name__}: {exc}"


def check(task: str, dataset: str, config: str | None, rows: int) -> dict[str, Any]:
    quoted = urllib.parse.quote(dataset, safe="/")
    out: dict[str, Any] = {"task": task, "dataset": dataset, "config": config}
    info, error = _try(HUB + quoted)
    if info is not None:
        card = info.get("cardData") or {}
        out.update(main_sha=info.get("sha"), gated=info.get("gated"), private=info.get("private"),
                   license=card.get("license"), last_modified=info.get("lastModified"))
    else:
        out["hub_error"] = error
    refs, error = _try(HUB + quoted + "/refs")
    if refs is not None:
        out["parquet_ref_sha"] = next((c.get("targetCommit") for c in refs.get("converts", [])
                                       if c.get("ref") == "refs/convert/parquet"), None)
    splits, error = _try(VIEWER + "splits?dataset=" + urllib.parse.quote(dataset, safe=""))
    if splits is None:
        out["viewer_error"] = error
        return out
    configs = sorted({s["config"] for s in splits.get("splits", [])})
    out["configs"] = configs
    chosen = config or ("default" if "default" in configs else (configs[0] if configs else None))
    out["config_used"] = chosen
    detail, error = _try(VIEWER + f"info?dataset={urllib.parse.quote(dataset, safe='')}&config={chosen}")
    if detail is not None:
        dataset_info = detail.get("dataset_info") or {}
        out["features"] = dataset_info.get("features")
        out["splits"] = {name: s.get("num_examples") for name, s in (dataset_info.get("splits") or {}).items()}
    else:
        out["info_error"] = error
    first_split = next((s["split"] for s in splits.get("splits", []) if s["config"] == chosen), None)
    if first_split and rows > 0:
        sample, error = _try(VIEWER + f"first-rows?dataset={urllib.parse.quote(dataset, safe='')}"
                             f"&config={chosen}&split={first_split}")
        if sample is not None:
            out["first_rows_split"] = first_split
            out["first_rows"] = [_short(r.get("row", {})) for r in sample.get("rows", [])[:rows]]
        else:
            out["first_rows_error"] = error
    return out


def _short(row: dict[str, Any], limit: int = 160) -> dict[str, Any]:
    out = {}
    for key, value in row.items():
        text = json.dumps(value, ensure_ascii=False)
        out[key] = text if len(text) <= limit else text[:limit] + "..."
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", help="check one dataset instead of the candidate list")
    parser.add_argument("--config", default=None)
    parser.add_argument("--rows", type=int, default=2)
    parser.add_argument("--out", default=None, help="write the JSON report here")
    args = parser.parse_args()
    items = [("adhoc", args.dataset, args.config)] if args.dataset else CANDIDATES
    report = [check(task, dataset, config, args.rows) for task, dataset, config in items]
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        with open(args.out, "w") as handle:
            handle.write(text + "\n")
    for item in report:
        problems = [k for k in item if k.endswith("_error")]
        print(f"{item['task']:<11} {item['dataset']:<42} sha={str(item.get('main_sha'))[:12]} "
              f"parquet={str(item.get('parquet_ref_sha'))[:12]} gated={item.get('gated')} "
              f"license={item.get('license')} splits={item.get('splits')} "
              f"{'PROBLEMS: ' + ','.join(problems) if problems else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
