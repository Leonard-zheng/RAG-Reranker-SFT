import time
from src.retriever.bm25_retriever import BM25
from src.retriever.milvus_retriever import MilvusRetriever
from src.client.llm_local_client import request_chat
from src.reranker.bge_m3_reranker import BGEM3ReRanker
from src.constant import bge_reranker_model_path
from src.utils import merge_docs, post_processing

bge_model_path = bge_reranker_model_path

# warmstart
bm25_retriever = BM25(None, retrieve=True)
milvus_retriver = MilvusRetriever(None, True)
bge_m3_reranker = BGEM3ReRanker(model_path=str(bge_model_path))
milvus_retriver.retrieve_topk("这是一条测试数据", topk=3)

while True:
    query = input("输入->")

    # BM25召回
    t1 = time.time()
    bm25_docs = bm25_retriever.retrieve_topk(query, topk=10)
    print("BM25召回样例：")
    print(bm25_docs)
    print("=" * 100)
    t2 = time.time()
    print("BM25召回耗时：", t2 - t1)

    # BGE-M3稠密、稀疏召回+RRF 初排
    milvus_docs = milvus_retriver.retrieve_topk(query, topk=10)
    print("BGE-M3召回样例:")
    print(milvus_docs)
    t3 = time.time()
    print("=" * 100)
    print("BGE-M3召回耗时：", t3 - t2)

    # 去重
    merged_docs = merge_docs(bm25_docs, milvus_docs)
    print(merged_docs)
    print("=" * 100)

    # 精排
    ranked_docs = bge_m3_reranker.rank(query, merged_docs, topk=5)
    print(ranked_docs)
    print("=" * 100)

    # 答案
    context = "\n".join([f"【{idx + 1}】" + doc.page_content for idx, doc in enumerate(ranked_docs)])
    res_handler = request_chat(query, context, stream=True)
    response = ""

    for r in res_handler:
        uttr = r.choices[0].delta.content
        response += uttr
        print(uttr, end='')
    print("\n" + "=" * 100)

    # 后处理
    answer = post_processing(response, ranked_docs)
    print("\n答案->", answer)
