import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from langchain_core.documents import Document


class BGEM3ReRanker:
    def __init__(self, model_path, max_length=4096, device=None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
        self.model.eval()

        if device is None:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        # FP16 on CUDA only; MPS/CPU keep FP32 for stability.
        if self.device == "cuda":
            self.model.half()
        self.model.to(self.device)
        self.max_length = max_length

    def rank(self, query, candidate_docs, topk=10) -> list[Document]:
        pairs = [(query, doc.page_content) for doc in candidate_docs]
        with torch.no_grad():
            inputs = self.tokenizer(
                pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=self.max_length,
            )
            inputs = inputs.to(self.device)
            scores = self.model(**inputs, return_dict=True).logits.squeeze(-1)
        scores = scores.detach().cpu().numpy()
        response = [
            doc
            for score, doc in sorted(
                zip(scores, candidate_docs), reverse=True, key=lambda x: x[0]
            )
        ][:topk]
        return response

if __name__ == "__main__":
    bge_reranker_large = "./models/BAAI/bge-reranker-v2-m3/"
    bge_rerank = BGEM3ReRanker(bge_reranker_large)
    query = "今天天气怎么样"
    docs = ["你好", "今天天气不错", "今天有雨吗"]
    docs = [Document(page_content=doc, metadata={}) for doc in docs]
    response = bge_rerank.rank(query, docs)
    print(response)
