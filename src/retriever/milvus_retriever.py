"""对 query 编码后做 hybrid 检索，按 unique_id 去 Mongo 找原文档并返回 topk。"""

import hashlib
import time
from pymilvus.model.hybrid import BGEM3EmbeddingFunction
from langchain_core.documents import Document
import torch
from src.constant import test_doc_path, bge_m3_model_path
from src.config.settings import settings
from src.client.mongodb_config import MongoConfig
from src.client.milvus_config import MilvusConfig

mongo_col_name = settings.mongo_collection_name
mongo_collection = MongoConfig.get_collection(mongo_col_name)
if torch.cuda.is_available():
    device="cuda"
elif torch.backends.mps.is_available():
    device="mps"
else:
    device="cpu"
embedding_handler = BGEM3EmbeddingFunction(model_name=bge_m3_model_path, device=device)


class MilvusRetriever:
    def __init__(self, docs: list[Document]|None, retrieve=False):
        # 如果非检索阶段，先构建索引并储存数据
        if not retrieve:
            self.save_vectorstore(docs)

    def save_vectorstore(self, docs: list[Document]):
        page_contents = [doc.page_content for doc in docs]
        unique_ids = [doc.metadata["unique_id"] for doc in docs]

        text_embeddings = embedding_handler(page_contents)
        dense_dim = embedding_handler.dim["dense"]

        # 建立集合和索引
        MilvusConfig.setup_collections(dense_dim)

        # 插入数据
        MilvusConfig.insert_docs(docs, text_embeddings["sparse"], text_embeddings["dense"])

    def retrieve_topk(self, query: str, topk=10) -> list[Document]:
        # 召回 topk 个 doc

        # 检索 topk
        query_embedding = embedding_handler.encode_queries([query])
        hybrid_res = MilvusConfig.hybrid_search(query_embedding["dense"], query_embedding["sparse"], topk)[0]

        # 关联 mongo 数据
        related_docs = []
        for result in hybrid_res:
            search_res = mongo_collection.find_one({"unique_id": result["unique_id"]})
            if search_res is None:
                print(f"missing mongo doc, unique_id={result['unique_id']}")
                continue
            doc = Document(page_content=search_res["page_content"], metadata=search_res["metadata"])
            related_docs.append(doc)

        return related_docs


if __name__ == "__main__":
    with test_doc_path.open("r") as f:
        texts = [k.strip() for k in f.readlines()]
    docs = []
    for text in texts:
        unique_id = hashlib.md5(text.encode("utf-8")).hexdigest()
        metadata = {"unique_id": unique_id}
        docs.append(Document(page_content=text, metadata=metadata))

    retriever = MilvusRetriever(docs, retrieve=True)
    query = "Model3支持的钥匙类型"
    results = retriever.retrieve_topk(query, 2)
    for res in results:
        print(res)
        print("=" * 100)
