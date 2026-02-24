from tqdm import tqdm
import json
from langchain_core.documents import Document

from src.reranker.bge_m3_reranker import BGEM3ReRanker
from src.constant import bge_reranker_model_path,base_dir,bge_reranker_tuned_model_path,bge_reranker_tuned_model_path1,bge_reranker_tuned_model_path2

data_path=base_dir/"data/qa_pairs/test_data_with_response.json"
res_path=base_dir/"data/rerank_eval/test_data_reranked_bge_tune_compare.json"
test_data=[]
with open(data_path) as fd:
    for line in fd:
        test_data.append(json.loads(line))

base_reranker = BGEM3ReRanker(str(bge_reranker_tuned_model_path))
base_reranker1 = BGEM3ReRanker(str(bge_reranker_tuned_model_path1))
base_reranker2 = BGEM3ReRanker(str(bge_reranker_tuned_model_path2))


res=[]

with open(res_path,"w") as fd:
    for info in tqdm(test_data):
        query=info["query"]
        merged_docs=info["merged_docs"]
        candidates = [Document(page_content=d, metadata={}) for d in merged_docs]
        reranked_docs=base_reranker.rank(query, candidates, topk=5)
        reranked_docs1 = base_reranker1.rank(query, candidates, topk=5)
        reranked_docs2 = base_reranker2.rank(query, candidates, topk=5)
        item={
            "query": query,
            "reranked_docs": [doc.page_content for doc in reranked_docs],
            "reranked_docs1": [doc.page_content for doc in reranked_docs1],
            "reranked_docs2": [doc.page_content for doc in reranked_docs2],
            "teacher_docs": info["reranked_docs"],
        }
        fd.write(json.dumps(item,ensure_ascii=False)+"\n")




