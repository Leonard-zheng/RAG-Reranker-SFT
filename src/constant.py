from pathlib import Path

base_dir = Path(__file__).resolve().parents[1]
# print(base_dir)
# from sentence_transformers import SentenceTransformer

# 数据路径
pdf_path = base_dir / "data/Tesla.pdf"
test_doc_path = base_dir / "data/ut/test_docs.txt"
image_save_dir = base_dir / "data/saved_images"
clean_docs_path = base_dir / "data/processed_docs/clean_docs.pkl"
raw_docs_path = base_dir / "data/processed_docs/raw_docs.pkl"
split_docs_path = base_dir / "data/processed_docs/split_docs.pkl"
stopwords_path = base_dir / "data/stopwords.txt"
useless_query_path = base_dir/"data/ut/raw_general_chats.txt"

# 索引路径
bm25_pickle_path = base_dir / "data/saved_index/bm25retriever.pkl"
tfidf_pickle_path = base_dir / "data/saved_index/tfidfretriever.pkl"
milvus_db_path = base_dir / "data/saved_index/milvus.db"
faiss_db_path = base_dir / "data/saved_index/faiss.db"
faiss_qwen_db_path = base_dir / "data/saved_index/faiss_qwen.db"

# 模型路径
m3e_small_model_path = base_dir / "models/AI-ModelScope/m3e-small"
bge_m3_model_path = base_dir / "models/BAAI/bge-m3"
qwen3_4b_reranker_model_path = base_dir / "models/Qwen3-Reranker-4B"
bge_reranker_model_path = base_dir / "models/BAAI/bge-reranker-v2-m3"

#选择效果最好的 reranker 模型
bge_reranker_tuned_model_path = base_dir / "RAG-Retrieval/rag_retrieval/train/reranker/output/bert2/runs/checkpoints/checkpoint_2/"
bge_reranker_tuned_model_path2 = base_dir / "RAG-Retrieval/rag_retrieval/train/reranker/output/bert2/runs/checkpoints/checkpoint_0/"
bge_reranker_tuned_model_path1 = base_dir / "RAG-Retrieval/rag_retrieval/train/reranker/output/bert2/runs/checkpoints/checkpoint_1/"

qwen3_8b_model_path= base_dir/"models/Qwen3-8B"
qwen3_8b_tune_model_name = base_dir/"LlamaFactory/output/qwen3_lora_sft"
text2vec_model_path = base_dir / "models/text2vec-base-chinese"

# from sentence_transformers import SentenceTransformer
#
# if __name__=="__main__":
#     model = SentenceTransformer(
#         "moka-ai/m3e-small",
#         cache_folder=m3e_small_model_path,
#         device="cpu"
#     )
#     emb = model.encode(["你好", "今天天气不错"], normalize_embeddings=True)
#     print(emb.shape)
