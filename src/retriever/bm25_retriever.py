import pickle
import jieba
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from uuid import uuid4

from src.constant import bm25_pickle_path, stopwords_path

with stopwords_path.open() as f:
    tokens = f.readlines()
    _stopwords = {t.strip() for t in tokens}


class BM25:
    def __init__(self, docs: list[Document]|None, retrieve: bool = False):
        # 创建待编码文档集
        self.documents = docs

        # 初始化BM检索器
        self.retriever = self.get_BM25_retriever(retrieve=retrieve)

    def get_BM25_retriever(self, retrieve):
        """获取BM25检索器，如果已存在则加载，否则创建并持久化"""
        if retrieve and bm25_pickle_path.exists():
            bm25_retriever = pickle.load(bm25_pickle_path.open("rb"))
        else:
            bm25_pickle_path.parent.mkdir(parents=True, exist_ok=True)
            bm25_retriever = BM25Retriever.from_documents(self.documents, preprocess_func=self.tokenize)
            pickle.dump(bm25_retriever, bm25_pickle_path.open("wb"))
        return bm25_retriever

    def tokenize(self, text):
        """使用 jieba 进行中文分词"""
        tokens = jieba.lcut(text)
        return [t for t in tokens if t not in _stopwords]

    def retrieve_topk(self, query: str, topk: int = 10) -> list[Document]:
        """获得得分在 topk的文档和分数"""
        self.retriever.k = topk
        ans_docs = self.retriever.invoke(query)
        return ans_docs


if __name__ == "__main__":
    texts = ["打开车窗", "空调加热", "加热座椅"]
    docs = []
    for text in texts:
        unique_id = str(uuid4())
        metadata = {"unique_id": unique_id}
        docs.append(Document(page_content=text, metadata=metadata))
    bm25 = BM25(docs)
    bm25_res = bm25.retrieve_topk("座椅加热", 1)
    print(bm25_res)
