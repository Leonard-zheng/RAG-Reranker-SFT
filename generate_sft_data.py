import json
import re
import random
import time
from more_itertools import divide
from tqdm import tqdm

from src.client.llm_chat_client import request_chat, LLM_CHAT_PROMPT
# from src.retriever.bm25_retriever import BM25
# from src.retriever.milvus_retriever import MilvusRetriever
# from src.reranker.qwen3_reranker_vllm import Qwen3ReRankervLLM
# from src.constant import qwen3_4b_reranker_model_path
# from src.utils import merge_docs

# random.seed(42)

# warmstart
# bm25_retriever = BM25(None, retrieve=True)
# milvus_retriver = MilvusRetriever(None, True)
# qwen3_reranker = Qwen3ReRankervLLM(model_path=str(qwen3_4b_reranker_model_path))
# milvus_retriver.retrieve_topk("这是一条测试数据", topk=3)

# with open("data/qa_pairs/train_qa_pair.json") as fd:
#     train_qa_pairs = json.load(fd)
#
# t1 = time.time()
# err_cnt = 0
# with open("data/qa_pairs/train_data.json", "w") as output_handler:
#     for item in tqdm(train_qa_pairs, desc="train_data.json文件写入"):
#         try:
#             query = item["question"].strip()
#             bm25_docs = bm25_retriever.retrieve_topk(query, topk=5)
#             milvus_docs = milvus_retriver.retrieve_topk(query, topk=10)
#             merged_docs = merge_docs(bm25_docs, milvus_docs)
#             ranked_docs = qwen3_reranker.rank(query, merged_docs, topk=5)
#             context = "\n".join([f"【{idx + 1}】" + doc.page_content for idx, doc in enumerate(ranked_docs)])
#             # try:
#             #     response = request_chat(query, context)
#             # except Exception as e:
#             #     print("error in response:", e, "id:", item["unique_id"])
#             #     response = "无答案"
#             r_docs = [d.page_content for d in ranked_docs]
#             all_docs = [d.page_content for d in merged_docs]
#
#             # context:list[str]是所有的rerank后的文档，all_docs是去重后的
#             info = {
#                 "query": query,
#                 "reranked_docs": r_docs,
#                 "context": context,
#                 "merged_docs": all_docs,
#                 "response": None, # 无卡阶段再添加
#             }
#             info = json.dumps(info, ensure_ascii=False)
#             output_handler.write(info + "\n")
#         except Exception as e:
#             err_cnt += 1
#             print("error at start:", e, "id:", item["unique_id"])
# t2 = time.time()
# print(f"train_data.json生成耗时：{t2 - t1}秒, errors={err_cnt}")
#
# #测试数据来生成
# with open("data/qa_pairs/test_qa_pair.json") as fd:
#     test_qa_pairs = json.load(fd)
#
# t1 = time.time()
# error_cnt=0
# with open("data/qa_pairs/test_data.json", "w") as output_handler:
#     for item in tqdm(test_qa_pairs, desc="test_data.json文件写入"):
#         try:
#             query = item["question"].strip()
#             bm25_docs = bm25_retriever.retrieve_topk(query, topk=5)
#             milvus_docs = milvus_retriver.retrieve_topk(query, topk=10)
#             merged_docs = merge_docs(bm25_docs, milvus_docs)
#             ranked_docs = qwen3_reranker.rank(query, merged_docs, topk=5)
#             context = "\n".join([f"【{idx + 1}】" + doc.page_content for idx, doc in enumerate(ranked_docs)])
#             # try:
#             #     response = request_chat(query, context)
#             # except Exception as e:
#             #     print("error in response:", e, "id:", item["unique_id"])
#             #     response = "无答案"
#             r_docs = [d.page_content for d in ranked_docs]
#             all_docs = [d.page_content for d in merged_docs]
#
#             # reranked_docs:list[str]是所有的rerank后的文档，merged_docs是去重后的
#             info = {
#                 "query": query,
#                 "reranked_docs": r_docs,
#                 "context": context,
#                 "merged_docs": all_docs,
#                 "response": None,  # 无卡阶段再添加
#             }
#             info = json.dumps(info, ensure_ascii=False)
#             output_handler.write(info + "\n")
#         except Exception as e:
#             err_cnt+=1
#             print("error at start:", e, "id:", item["unique_id"])
#             pass
# t2 = time.time()
# print(f"test_data.json生成耗时：{t2 - t1}秒,error 数量{err_cnt}")


# ========================================================================
#正式生产训练和测试集数据

def clean_response(response:str)->str:
    all_cities = re.findall(r"【(.*?)】", response)
    cites = []
    for cite in all_cities:
        # 清理多余的括号
        cite = re.sub(r"[{}【】]", "", cite)
        # 统一把英文逗号换成中文的
        cite = cite.replace(",", "，")
        cite = [int(k) for k in cite.split('，') if k.strip().isdigit()]
        cites.extend(cite)
    cites = sorted(list(set(cites)))
    cites = ",".join([str(c) for c in cites])

    # 去掉 response 里面的多余的换行符和空格和 markdown 符号
    s = re.sub(r"\n{2,}", "\n", response)
    s = re.sub(r" {2,}", " ", s)
    s = s.replace("**", "")
    # 去掉 response 里面的括号和引用
    answer = re.sub(r"【.*?】，", "", s).strip()
    answer = re.sub(r"【.*?】, *", "", answer).strip()
    answer = re.sub(r"【.*?】", "", answer).strip()
    answer = re.sub(r"[【】{}]","",answer).strip()


    if cites:
        format_answer = answer + "\n" + f"【{cites}】"
    else:
        format_answer = "无答案"
    return format_answer

if __name__ == "__main__":
    MAX_INPUT_SIZE = 4096
    RERANK_DEV_SIZE = 1000
    # TEST_RATE = 0.08
    summary_train_handler = open("./data/summary_data/train.json", "w")
    summary_test_handler = open("./data/summary_data/test.json", "w")
    rerank_train_handler = open("./data/rerank_data/train.json", "w")
    rerank_dev_handler = open("./data/rerank_data/dev.json", "w")
    rerank_test_handler = open("./data/rerank_data/test.json", "w")

    summary_train = []
    summary_test = []
    rerank_train = []
    rerank_test = []

    fd = open("data/qa_pairs/train_data_with_response.json")
    for line in fd:
        info = json.loads(line)
        response = info["response"]
        # 产出训练用 format_answer
        format_answer = clean_response(response)
        context = info["context"]
        if len(context) > MAX_INPUT_SIZE:
            context = context[:MAX_INPUT_SIZE]

        query = info["query"]
        instruction = LLM_CHAT_PROMPT.format(context=context, query=query)
        item = {
            "query": query,
            "context": context,
            "instruction": instruction,
            "input": "",
            "output": format_answer
        }

        #
        neg_docs = [doc for doc in info["merged_docs"] if doc not in info["reranked_docs"]]


        summary_train.append(item)

        if format_answer != "无答案":
            positive = info["reranked_docs"][0]
            middle = random.choice(info["reranked_docs"][-2:])
            rerank_train.append({"query": query, "content": positive, "label": 2})
            rerank_train.append({"query": query, "content": middle, "label": 1})

            if neg_docs:
                negative = random.choice(neg_docs)
                rerank_train.append({"query": query, "content": negative, "label": 0})
        else:
            negative = random.choice(info["merged_docs"])
            rerank_train.append({"query": query, "content": negative, "label": 0})

    rerank_train = [item for item in rerank_train if len(item["query"]) > 0 and len(item["content"]) > 0]
    random.shuffle(rerank_train)

    split_idx = max(0, len(rerank_train) - RERANK_DEV_SIZE)
    rerank_dev = rerank_train[split_idx:]
    rerank_train = rerank_train[:split_idx]
    print("Rerank Train size:", len(rerank_train))

    for item in rerank_train:
        rerank_train_handler.write(json.dumps(item, ensure_ascii=False) + "\n")
    for item in rerank_dev:
        rerank_dev_handler.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("Summary Train size:", len(summary_train))
    summary_train_handler.write(json.dumps(summary_train, ensure_ascii=False, indent=4))


    # ========================================================================
    # 测试集写入
    fd = open("data/qa_pairs/test_data_with_response.json")
    for line in fd:
        info = json.loads(line)
        response = info["response"]
        # 产出训练用 format_answer
        format_answer=clean_response(response)
        context = info["context"]
        if len(context) > MAX_INPUT_SIZE:
            context = context[:MAX_INPUT_SIZE]

        query = info["query"]
        instruction = LLM_CHAT_PROMPT.format(context=context, query=query)
        item = {
            "query": query,
            "context": context,
            "instruction": instruction,
            "input": "",
            "output": format_answer
        }
        summary_test.append(item)

        neg_docs = [doc for doc in info["merged_docs"] if doc not in info["reranked_docs"]]

        # 测试集只测试一组候选的相对顺序。
        if format_answer != "无答案":
            content_list = [info["reranked_docs"][0], random.choice(info["reranked_docs"][-2:])]
            if neg_docs:
                content_list.append(random.choice(neg_docs))
            rerank_test.append({"query": query, "content": content_list})

    print("Rerank Test size:", len(rerank_test))
    for item in rerank_test:
        rerank_test_handler.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("Summary Test size:", len(summary_test))
    summary_test_handler.write(json.dumps(summary_test, ensure_ascii=False, indent=4))