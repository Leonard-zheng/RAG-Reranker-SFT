import argparse
import json
import math
import re
import time
import warnings
from pathlib import Path
from statistics import mean

import httpx
from openai import OpenAI
from ragas import EvaluationDataset, evaluate
from ragas.llms import llm_factory
from ragas.run_config import RunConfig

from src.config.settings import settings

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"ragas\.metrics")
try:
    from ragas.metrics.collections import LLMContextPrecisionWithoutReference, LLMContextRecall
except ImportError:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.metrics import LLMContextPrecisionWithoutReference, LLMContextRecall

# Fixed config
QA_PATH = "data/qa_pairs/test_qa_pair.json"
BEFORE_PATH = "LlamaFactory/data/test_pred_before.json"
AFTER_PATH = "LlamaFactory/data/test_pred_after.json"
OUT_DIR = Path("LlamaFactory/data/ragas_scores")
OUT_LOG_FILE = OUT_DIR / "ragas_scores.log"
SCORES_DIR = OUT_DIR / "scores"

MAX_WORKERS = 5
BATCH_SIZE = 1
RUN_TIMEOUT = 45
MAX_RETRIES = 1
MAX_WAIT = 5
REQUEST_TIMEOUT = 30.0
MAX_TOKENS = 8192
MAX_DOC_CHARS = 0  # 0 means no truncation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one Ragas metric on one split.")
    parser.add_argument("--dataset", choices=["before", "after"], required=True)
    parser.add_argument("--metric", choices=["precision", "recall"], required=True)
    parser.add_argument("--api-key-index", type=int, choices=[1, 2, 3], default=1)
    return parser.parse_args()


def load_reference_map() -> dict[str, str]:
    with open(QA_PATH) as f:
        rows = json.load(f)
    return {row["question"].strip(): row["answer"].strip() for row in rows}


def load_eval_rows(pred_path: str, query_to_ref: dict[str, str]) -> tuple[list[dict], int]:
    with open(pred_path) as f:
        rows = json.load(f)

    data = []
    skipped = 0
    for row in rows:
        query = str(row.get("query", "")).strip()
        if query not in query_to_ref:
            skipped += 1
            continue

        docs = row.get("ranked_docs", [])
        if not isinstance(docs, list):
            docs = [str(docs)]
        docs = [str(d) for d in docs]
        if MAX_DOC_CHARS > 0:
            docs = [d[:MAX_DOC_CHARS] for d in docs]

        answer = re.sub(r"【.*?】", "", str(row.get("response", "")).strip()).strip()
        data.append(
            {
                "user_input": query,
                "response": answer,
                "retrieved_contexts": docs,
                "reference": query_to_ref[query],
            }
        )
    return data, skipped


def build_metric(metric_name: str, llm):
    if metric_name == "precision":
        return LLMContextPrecisionWithoutReference(llm=llm)
    return LLMContextRecall(llm=llm)


def score_to_text(value) -> str:
    if isinstance(value, (int, float)) and math.isnan(float(value)):
        return "NaN"
    return str(value)


def select_api_key(index: int) -> str:
    key_map = {
        1: settings.gemini_api_key,
        2: settings.gemini_api_key2,
        3: settings.gemini_api_key3,
    }
    key = key_map.get(index)
    if not key:
        raise RuntimeError(f"GEMINI_API_KEY{'' if index == 1 else index} is not configured.")
    return key


def main() -> None:
    args = parse_args()

    pred_path = BEFORE_PATH if args.dataset == "before" else AFTER_PATH
    query_to_ref = load_reference_map()
    eval_rows, skipped = load_eval_rows(pred_path, query_to_ref)
    if not eval_rows:
        raise RuntimeError("No valid rows to evaluate.")

    dataset = EvaluationDataset.from_list(eval_rows)

    timeout = httpx.Timeout(REQUEST_TIMEOUT, connect=min(10.0, REQUEST_TIMEOUT))
    http_client = httpx.Client(trust_env=False, timeout=timeout)
    api_key = select_api_key(args.api_key_index)
    client = OpenAI(
        api_key=api_key,
        base_url=settings.gemini_base_url,
        http_client=http_client,
        max_retries=0,
    )

    llm = llm_factory(
        model=settings.gemini_model_name,
        client=client,
        max_tokens=MAX_TOKENS,
        temperature=0,
    )
    metric = build_metric(args.metric, llm)

    run_cfg = RunConfig(
        timeout=RUN_TIMEOUT,
        max_retries=MAX_RETRIES,
        max_wait=MAX_WAIT,
        max_workers=MAX_WORKERS,
    )

    print(
        f"Start: dataset={args.dataset}, metric={args.metric}, "
        f"samples={len(eval_rows)}, skipped={skipped}, api_key_index={args.api_key_index}"
    )

    t1 = time.time()
    result = evaluate(
        dataset,
        metrics=[metric],
        run_config=run_cfg,
        raise_exceptions=False,
        batch_size=BATCH_SIZE,
        show_progress=True,
    )
    elapsed = time.time() - t1

    metric_col = metric.name
    values = []
    nan_count = 0
    for row in result.scores:
        value = row.get(metric_col)
        if isinstance(value, (int, float)):
            if math.isnan(float(value)):
                nan_count += 1
                continue
            values.append(float(value))
    mean_score = mean(values) if values else None

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    ts_file = time.strftime("%Y%m%d_%H%M%S")
    run_score_dir = SCORES_DIR / f"{args.dataset}_{args.metric}_{ts_file}"
    run_score_dir.mkdir(parents=True, exist_ok=True)

    # Write one file per score for full traceability.
    for idx, row in enumerate(result.scores, start=1):
        score_text = score_to_text(row.get(metric_col))
        payload = {
            "index": idx,
            "dataset": args.dataset,
            "metric": args.metric,
            "question": eval_rows[idx - 1]["user_input"] if idx - 1 < len(eval_rows) else "",
            "score": score_text,
        }
        out = run_score_dir / f"{idx:04d}.json"
        with out.open("w") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = (
        f"{ts} dataset={args.dataset} metric={args.metric} "
        f"score={mean_score} elapsed={elapsed:.2f}s samples={len(eval_rows)} "
        f"valid={len(values)} nan={nan_count} skipped={skipped} scores_dir={run_score_dir}\n"
    )
    with OUT_LOG_FILE.open("a") as f:
        f.write(line)

    print(f"Done. mean_score={mean_score}, elapsed={elapsed:.2f}s")
    print(f"Valid={len(values)}, NaN={nan_count}")
    print(f"Scores written to: {run_score_dir}")
    print(f"Appended: {OUT_LOG_FILE}")

    client.close()
    http_client.close()


if __name__ == "__main__":
    main()
