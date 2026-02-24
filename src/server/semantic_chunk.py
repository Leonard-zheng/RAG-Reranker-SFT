"""
semantic_chunker_service.py

提供语义切分服务：将输入文本按句子编码为 embedding，
通过层次聚类生成语义chunk，并返回 chunk 列表。

主要入口：
- POST /v1/semantic_chunks

"""
import gc
import re
import math
from collections import defaultdict
import uvicorn
import torch
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
# from sse_starlette import EventSourceResponse
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

from src import constant

gc.collect()
torch.cuda.empty_cache()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_min_chunk_size = 50  # 后面用来合并“太短的小块”。
_min_doc_size = 256  # 文档长度太短则不做语义切分，直接返回。

embedding_model: SentenceTransformer | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 生命周期管理
    global embedding_model
    embedding_model = SentenceTransformer("moka-ai/m3e-small",cache_folder=constant.m3e_small_model_path, device=str(device))
    yield
    embedding_model = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


app = FastAPI(lifespan=lifespan)

# 允许任何来源跨域调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# 请求体：整段文本
class SemanticRequest(BaseModel):
    sentences: str
    group_size: int = 5


# 响应体：chunk列表
class ChunkResponse(BaseModel):
    chunks: list[str]


@app.post("/v1/semantic_chunks", response_model=ChunkResponse)
async def create_semantic_chunks(request: SemanticRequest) -> ChunkResponse:
    """
    将句子按语义相似度分组
    Args:
        sentences:待分组的文本
        group_size:每组的目标最大句子数
    Returns:
        合并后的分组文本列表
    Raises:
        HTTPException:当输入参数不合法时
    """

    if embedding_model is None:
        raise HTTPException(status_code=503, detail="Embedding model not initialized")

    # 参数校验
    if request.group_size < 1:
        raise HTTPException(status_code=400, detail="Invalid request")

    # 文档太短直接返回
    if len(request.sentences) <= _min_doc_size:
        return ChunkResponse(chunks=[request.sentences])

    # 优先处理Markdown标题“###”
    split_docs = re.split('(###)', request.sentences)
    split_docs = [k for k in split_docs if k.strip()]
    # 把每个###和后面的内容连起来放到一起
    if split_docs[0] == "###":
        split_docs = [''.join(split_docs[i:i + 2]) for i in range(0, len(split_docs), 2)]
    else:
        split_docs = [split_docs[0] + ''.join(split_docs[i:i + 2]) for i in range(1, len(split_docs), 2)]

    # 如果该段文本中已经根据标题有了切分，就直接返回
    if len(split_docs) > 1:
        return ChunkResponse(chunks=split_docs)

    # 否则按两个换行进行切段
    split_docs = request.sentences.split("\n\n")

    # 如果段落数不多，也直接返回
    if len(split_docs) <= request.group_size:
        return ChunkResponse(chunks=split_docs)

    # =====语义聚类：把段落聚成若干组=====
    n_clusters = max(1, math.ceil(len(split_docs) / request.group_size))

    # 生成embedding向量
    embeddings = embedding_model.encode(split_docs)

    # 使用余弦相似度的层次聚类
    clustering = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="cosine",
        linkage="average",
        compute_full_tree="auto"
    )

    try:
        labels = clustering.fit_predict(embeddings)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Clustering failed:{str(e)}")

    # 把同一簇的拼成一个文本，按label序号排序
    groups = defaultdict(list)
    for s, lb in zip(split_docs, labels):
        groups[int(lb)].append(s)
    result = {lb: "".join(groups[lb]) for lb in sorted(groups)}
    docs = list(result.values())

    # 合并small chunks：把太短的chunk放进前一个 chunk
    merged_docs = []
    index = 0
    while index < len(docs):
        cur_doc = docs[index]
        plus = 1
        for sub_idx in range(index + 1, len(docs)):
            if len(docs[sub_idx]) < _min_chunk_size:
                cur_doc += docs[sub_idx]
                plus += 1
            else:
                break
        index += plus
        merged_docs.append(cur_doc)
    print(merged_docs)

    return ChunkResponse(chunks=merged_docs)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=6000, workers=1)
