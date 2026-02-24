import os
import json
from openai import OpenAI
from tqdm import tqdm

from src.client.llm_chat_client import LLM_CHAT_PROMPT
from src.constant import qwen3_8b_model_path,base_dir
openai_api_key = "EMPTY"
openai_api_base = "http://localhost:8000/v1"

client = OpenAI(
    api_key=openai_api_key,
    base_url=openai_api_base,
)

query_to_context={}
with open(base_dir/"data/rerank_eval/test_data_reranked_bge_base.json") as fd:
    for line in fd:
        info=json.loads(line)
        query=info["query"].strip()
        reranked_docs=info["reranked_docs"]
        context = "\n".join([f"【{idx + 1}】" + doc for idx, doc in enumerate(reranked_docs)])
        query_to_context[query]=context


test_data = json.load(open("data/summary_test.json"))
for info in tqdm(test_data):
    query=info["query"]
    response=info["output"].strip()
    if response!="无答案" and query in query_to_context:
        context=query_to_context[query]
        content=LLM_CHAT_PROMPT.format(context=context,query=query)
    else:
        content=info["instruction"]

    chat_response = client.chat.completions.create(
        model=str(qwen3_8b_model_path),
        # model="output/qwen3_lora_sft_int4",
        messages=[{"role": "user", "content": content}],
        max_tokens=4096,
        frequency_penalty=0.2,
        temperature=0.001,
        top_p=0.95,
        extra_body={
            # "top_k": 1,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )
    info["response"] = chat_response.choices[0].message.content

with open("./data/summary_test_pred.json", "w") as fd:
    fd.write(json.dumps(test_data, ensure_ascii=False, indent=4))
