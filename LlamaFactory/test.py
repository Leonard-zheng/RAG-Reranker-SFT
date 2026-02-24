import os
import json
import re
from openai import OpenAI
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor,as_completed

from generate_sft_data import clean_response
from src.client.llm_client import llm_client
from src.client.llm_chat_client import LLM_CHAT_PROMPT,request_chat
from src.constant import qwen3_8b_model_path,base_dir,useless_query_path

# test_data = json.load(open("data/summary_test.json"))
#
#
# for info in tqdm(test_data):
#     query=info["query"]
#     context=info["context"]
#     insruction=LLM_CHAT_PROMPT.format(context=context,query=query)
#     info["instruction"]=insruction
#
# with open("data/summary_test.json", "w") as fd:
#     fd.write(json.dumps(test_data, ensure_ascii=False, indent=4))

#
#
data = json.load(open("data/summary_test.json"))
neg_queries=open(useless_query_path).readlines()
neg_queries=set([q.strip() for q in neg_queries])

complete_data=json.load(open("data/query_to_response_1.json"))

cnt=0
train_data=[]
for i,info in enumerate(data):
    query=info["query"]
    output=info["output"]
    if output=="无答案" and query not in neg_queries:
        if complete_data[query].strip()!="无答案":
            response=complete_data[query].strip()
            response=clean_response(response)
            info["output"]=response
            cnt+=1
            context=info["context"]
            # train_data.append((query, context))
            print(f"query:{query}\noutput:{output}\n\n")
            # print(f"response:{response}\n\n")
            # print(f"context:{context}\n\n")
            print("-----------------------------\n\n")
print(cnt)

with open("data/summary_test.json", "w") as fd:
    json.dump(data,fd,ensure_ascii=False,indent=4)

# query_to_response = {}
# #
# with ThreadPoolExecutor(max_workers=20) as ex:
#     future_to_query={ex.submit(request_chat,query,context,llm_client):query for query,context in train_data}
#     for f in tqdm(as_completed(future_to_query),total=len(train_data)):
#         query=future_to_query[f]
#         try:
#             response=f.result().strip()
#             if response:
#                 query_to_response[query]=response
#         except Exception as e:
#             print("Train-error in request_chat:",e,"query:",query)
#
# with open("data/query_to_response_2.json","w") as fd:
#     json.dump(query_to_response,fd,ensure_ascii=False,indent=4)