import json
import time
from more_itertools import divide
from tqdm import tqdm
import concurrent.futures
from concurrent.futures import as_completed,ThreadPoolExecutor
from more_itertools import batched

from src.client.llm_chat_client import request_chat
from src.client.llm_client import llm_client,llm_client2,llm_client3

#无卡阶段添加response 字段的内容,多线程并发生成response
# train_data=[]
# data=[]
# time1=time.time()
# with open("data/qa_pairs/train_data_clean.json") as fd:
#     for line in fd:
#         info=json.loads(line)
#         data.append(info)
#         if info["response"] is None:
#             query=info["query"].strip()
#             context=info["context"].strip()
#             train_data.append((query,context))
#
# #并发调用 llm并写入文件
# query_to_response = {}
# train_data_groups=[list(d) for d in batched(train_data, 200)]
# with open("data/qa_pairs/train_data_with_response.json","a") as output_handler:
#     for idx,group in enumerate(train_data_groups):
#         if idx%3 in (0,1):
#             client=llm_client
#         else:
#             client=llm_client2
#         with ThreadPoolExecutor(max_workers=20) as ex:
#             future_to_query={ex.submit(request_chat,query,context,client):query for query,context in group}
#             for f in tqdm(as_completed(future_to_query),total=len(group),desc=f"生成response {idx+1}/{len(train_data_groups)}"):
#                 query=future_to_query[f]
#                 try:
#                     response=f.result().strip()
#                     if response:
#                         query_to_response[query]=response
#                 except Exception as e:
#                     print("Train-error in request_chat:",e,"query:",query)
#
#         # 把结果写回到train_data_clean.json
#         for info in data:
#             query = info["query"].strip()
#             if info["response"] is None and query in query_to_response:
#                 info["response"] = query_to_response[query]
#                 output_handler.write(json.dumps(info, ensure_ascii=False) + "\n")
#         output_handler.flush()
# time2=time.time()
# print(f"train_data_with_response.json生成耗时：{time2-time1}")
# print("="*100)


#对测试数据也生成 response
test_data=[]
data=[]
time1=time.time()
with open("../data/qa_pairs/test_data_clean.json") as fd:
    for line in fd:
        info=json.loads(line)
        data.append(info)
        if info["response"] is None:
            query=info["query"].strip()
            context=info["context"].strip()
            test_data.append((query,context))

#并发调用 llm并写入文件
query_to_response = {}
test_data_groups=[list(d) for d in batched(test_data, 200)]
with open("../data/qa_pairs/test_data_with_response.json", "a") as output_handler:
    for idx,group in enumerate(test_data_groups):
        if idx%3 in (0,1):
            client=llm_client3
        else:
            client=llm_client2
        with ThreadPoolExecutor(max_workers=20) as ex:
            future_to_query={ex.submit(request_chat,query,context,client):query for query,context in group}
            for f in tqdm(as_completed(future_to_query),total=len(group),desc=f"生成response {idx+1}/{len(test_data_groups)}"):
                query=future_to_query[f]
                try:
                    response=f.result().strip()
                    if response:
                        query_to_response[query]=response
                except Exception as e:
                    print("Test--error in request_chat:",e,"query:",query)

        # 把结果写回到train_data_clean.json
        for info in data:
            query = info["query"].strip()
            if info["response"] is None and query in query_to_response:
                info["response"] = query_to_response[query]
                output_handler.write(json.dumps(info, ensure_ascii=False) + "\n")
        output_handler.flush()

time2=time.time()
print(f"test_data_with_response.json生成耗时：{time2-time1}")
