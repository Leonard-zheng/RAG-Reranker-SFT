"""评估微调前后的reranker 在 test_data_with_response.json 上的 nDCG@k"""
import argparse
import json
import math
import re
import hashlib

from src.reranker.bge_m3_reranker import BGEM3ReRanker
from src.constant import base_dir

def text_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()

def dcg_at_k(rels, k: int) -> float:
    rels = rels[:k]
    score = 0.0
    for i, rel in enumerate(rels, start=1):
        score += (2 ** rel - 1) / math.log2(i + 1)
    return score


def ndcg_at_k(pred_docs, rel_map, k: int):
    pred_rels = [rel_map.get(text_hash(doc), 0.0) for doc in pred_docs]
    dcg = dcg_at_k(pred_rels, k)

    ideal_rels = sorted(rel_map.values(), reverse=True)
    idcg = dcg_at_k(ideal_rels, k)
    if idcg <= 0:
        return None
    return dcg / idcg


def build_teacher_rel_map(teacher_docs, k: int):
    teacher_top = teacher_docs[:k]
    rel_map = {}
    topn = len(teacher_top)
    for idx, doc in enumerate(teacher_top):
        rel = float(topn - idx)  # rank1 gets highest grade
        key = text_hash(doc)
        if key not in rel_map or rel > rel_map[key]:
            rel_map[key] = rel
    return rel_map


def parse_citations(response: str):
    all_cities = re.findall(r"【(.*?)】", response)
    cites = []
    for cite in all_cities:
        # 清理多余的括号
        cite = re.sub(r"[{}【】]", "", cite)
        # 统一把英文逗号换成中文的
        cite = cite.replace(",", "，")
        cite = [int(k) for k in cite.split('，') if k.strip().isdigit()]
        cites.extend(cite)
    cites = sorted(set(cites))
    return cites


def build_cite_rel_map(teacher_docs, response: str):
    cites = parse_citations(response)
    rel_map = {}
    for idx in cites:
        if 1 <= idx <= len(teacher_docs):
            key = text_hash(teacher_docs[idx - 1])
            rel_map[key] = 1.0
    return rel_map


def mean(values):
    return sum(values) / len(values) if values else 0.0


def main():
    k=5
    teacher_path=base_dir/"data/qa_pairs/test_data_with_response.json"
    raw_path=base_dir/"data/rerank_eval/test_data_reranked_bge_base.json"
    tune_path=base_dir/"data/rerank_eval/test_data_reranked_bge_tune_compare.json"

    teacher_base_scores = []
    teacher_tuned_scores = []
    cite_base_scores = []
    cite_tuned_scores = []

    with open(teacher_path) as fd:
        teacher_rows = [json.loads(line) for line in fd]

    with open(raw_path) as fd:
        rows = [json.loads(line) for line in fd]

    with open(tune_path) as fd:
        tune_rows = [json.loads(line) for line in fd]

    for teacher_row,row,tune_row in zip(teacher_rows,rows,tune_rows):
        response = teacher_row["response"].strip()
        if response == "无答案":
            continue
        if row["query"]!=tune_row["query"]:
            print("Query mismatch between raw and tuned data, skipping...",row["query"])
            continue
        base_ranked = row["reranked_docs"]
        teacher_docs = row["teacher_docs"]
        tuned_ranked = tune_row["reranked_docs2"]

        teacher_rel_map = build_teacher_rel_map(teacher_docs, k)
        ndcg_teacher_base = ndcg_at_k(base_ranked, teacher_rel_map, k)
        ndcg_teacher_tuned = ndcg_at_k(tuned_ranked, teacher_rel_map, k)
        if ndcg_teacher_base is not None:
            teacher_base_scores.append(ndcg_teacher_base)
        if ndcg_teacher_tuned is not None:
            teacher_tuned_scores.append(ndcg_teacher_tuned)

        cite_rel_map = build_cite_rel_map(teacher_docs, response)
        if cite_rel_map:
            ndcg_cite_base = ndcg_at_k(base_ranked, cite_rel_map, k)
            ndcg_cite_tuned = ndcg_at_k(tuned_ranked, cite_rel_map, k)
            if ndcg_cite_base is not None:
                cite_base_scores.append(ndcg_cite_base)
            if ndcg_cite_tuned is not None:
                cite_tuned_scores.append(ndcg_cite_tuned)

    print(f"Samples: {len(rows)}")
    print(f"nDCG@{k} (teacher) - base:  {mean(teacher_base_scores):.6f}")
    print(f"nDCG@{k} (teacher) - tuned: {mean(teacher_tuned_scores):.6f}")
    print(
        f"nDCG@{k} (teacher) - delta: {mean(teacher_tuned_scores) - mean(teacher_base_scores):+.6f}"
    )

    if cite_base_scores and cite_tuned_scores:
        print(f"nDCG@{k} (cite)    - base:  {mean(cite_base_scores):.6f}")
        print(f"nDCG@{k} (cite)    - tuned: {mean(cite_tuned_scores):.6f}")
        print(
            f"nDCG@{k} (cite)    - delta: {mean(cite_tuned_scores) - mean(cite_base_scores):+.6f}"
        )
        print(f"Cite-supervised samples: {len(cite_base_scores)}")
    else:
        print("No cite-supervised samples found in response.")


if __name__ == "__main__":
    main()
