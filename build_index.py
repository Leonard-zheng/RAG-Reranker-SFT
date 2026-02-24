import pickle
import time

from src.parser.pdf_parse import load_pdf, texts_split
from src.constant import raw_docs_path, clean_docs_path, split_docs_path
from src.client.llm_clean_client import request_llm_clean
from src.retriever.bm25_retriever import BM25
from src.retriever.milvus_retriever import MilvusRetriever

# 解析 pdf
if not raw_docs_path.exists():
    raw_docs = load_pdf()
    print("文档 page 数：", len(raw_docs))

    raw_docs_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_docs_path.open("wb") as f:
        pickle.dump(raw_docs, f)
else:
    with raw_docs_path.open("rb") as f:
        raw_docs = pickle.load(f)
        print("加载文档page 数:", len(raw_docs))
print("raw_docs类型:", type(raw_docs))

# 文本清洗和整理
if not clean_docs_path.exists():
    clean_docs = request_llm_clean(raw_docs)
    print("清洗后文档 page 数：", len(clean_docs))
    with clean_docs_path.open("wb") as f:
        pickle.dump(clean_docs, f)
else:
    with clean_docs_path.open("rb") as f:
        clean_docs = pickle.load(f)
        print("加载清洗后文档page 数:", len(clean_docs))

# 文档切分
if not split_docs_path.exists():
    split_docs = texts_split(clean_docs)
    print("解析后文档块总数：", len(split_docs))
    with split_docs_path.open("wb") as f:
        pickle.dump(split_docs, f)
else:
    with split_docs_path.open("rb") as f:
        split_docs = pickle.load(f)
        print("加载解析后文档块总数：", len(split_docs))

# 索引入库,第一次建索引的时候设置 retrieve=False,后面都改成 True
bm25_retriever = BM25(split_docs,False)
t1 = time.time()
candidate_docs = bm25_retriever.retrieve_topk("介绍一下离车后自动上锁功能",topk=3)
t2 = time.time()
print(f"召回用的时间是：{t2 - t1}")

print("BM25召回样例：")
print(candidate_docs)
print("="*100)

milvus_retriever=MilvusRetriever(split_docs,True)
t1 = time.time()
candidate_docs=milvus_retriever.retrieve_topk("介绍一下离车后自动上锁功能",topk=3)
t2 = time.time()
print(f"召回用的时间是：{t2 - t1}")

print("BGE-M3召回样例：")
print(candidate_docs)
