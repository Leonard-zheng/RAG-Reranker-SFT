import time
import json
from tqdm import tqdm

from src.retriever.bm25_retriever import BM25
from src.retriever.milvus_retriever import MilvusRetriever
from src.client.llm_local_client import request_chat
from src.constant import qwen3_8b_tune_model_name,qwen3_8b_model_path

from src.reranker.bge_m3_reranker import BGEM3ReRanker
from src.constant import bge_reranker_tuned_model_path
from src.utils import merge_docs
from generate_sft_data import clean_response

bge_model_path = str(bge_reranker_tuned_model_path)

model_path=str(qwen3_8b_tune_model_name)

# warmstart
# bm25_retriever = BM25(None, retrieve=True)
# milvus_retriver = MilvusRetriever(None, True)
# bge_m3_reranker = BGEM3ReRanker(model_path=bge_model_path)
# milvus_retriver.retrieve_topk("这是一条测试数据", topk=3)

data_path="data/summary_test.json"
data = json.load(open("data/test_pred_after.json"))
time_bm25=0
time_milvus=0
time_rerank=0
time_chat=0

res=[]
for info in tqdm(data):
    # query = info["query"].strip()
    # # BM25召回
    # t1 = time.time()
    # bm25_docs = bm25_retriever.retrieve_topk(query, topk=10)
    # # print("BM25召回样例：")
    # # print(bm25_docs)
    # # print("=" * 100)
    # t2 = time.time()
    # # print("BM25召回耗时：", t2 - t1)
    # time_bm25+=t2-t1
    #
    # # BGE-M3稠密、稀疏召回+RRF 初排
    # milvus_docs = milvus_retriver.retrieve_topk(query, topk=10)
    # # print("BGE-M3召回样例:")
    # # print(milvus_docs)
    # t3 = time.time()
    # # print("=" * 100)
    # # print("BGE-M3召回耗时：", t3 - t2)
    # time_milvus+=t3-t2
    #
    # # 去重
    # merged_docs = merge_docs(bm25_docs, milvus_docs)
    # # print(merged_docs)
    # # print("=" * 100)
    #
    # # 精排
    # t4=time.time()
    # ranked_docs = bge_m3_reranker.rank(query, merged_docs, topk=5)
    # t5=time.time()
    # time_rerank+=t5-t4
    # # print(ranked_docs)
    # # print("=" * 100)
    #
    # # 答案
    # context = "\n".join([f"【{idx + 1}】" + doc.page_content for idx, doc in enumerate(ranked_docs)])
    query = info["query"].strip()
    context = info["context"]
    ranked_docs = info["ranked_docs"]
    res_handler = request_chat(query, context, stream=True,model=model_path)

    response = ""

    for r in res_handler:
        uttr = r.choices[0].delta.content
        if uttr:
            response += uttr
        # print(uttr, end='')
    # print("\n" + "=" * 100)
    response=clean_response(response)
    # t6=time.time()
    # time_chat+=t6-t5
    item={
        "query": query,
        "response": response,
        "ranked_docs": ranked_docs,
        "context": context,
    }
    res.append(item)

with open("data/test_pred_after.json", "w") as fd:
    fd.write(json.dumps(res, ensure_ascii=False, indent=4))

# print(f"平均BM25召回耗时：{time_bm25/len(data)}秒")
# print(f"平均BGE-M3召回耗时：{time_milvus/len(data)}秒")
# print(f"平均精排耗时：{time_rerank/len(data)}秒")
# print(f"平均生成答案耗时：{time_chat/len(data)}秒")

