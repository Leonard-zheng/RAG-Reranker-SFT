import json
from tqdm import tqdm
from langchain_core.documents import Document
from concurrent.futures import ThreadPoolExecutor,as_completed
from more_itertools import batched

from src.gen_qa.prompts import KEYWORDS_PROMPT_TPL, JUDGE_PROMPT_TPL
from src.client.llm_base_client import chat
from src.client.llm_client import llm_client,llm_client2


# with open("data/qa_pairs/train_data.json") as fd:
#     train_data = [json.loads(line) for line in fd] #list[{"query":str,"reranked_docs":list[str],"context":str,"merged_docs":list[str],"response":str}]
# with open("data/qa_pairs/train_qa_pair.json") as fd:
#     train_qa_pair=json.load(fd) #list[{"unique_id":str,"question":str,"answer":str}]
#     print("train_qa_pair数：",len(train_qa_pair))

#1.给 train_qa_pair补上 keywords字段，内容从 test_qa_pair中提取，test_qa_pair.json的answer和train_qa_pair一样
# with open("data/qa_pairs/test_qa_pair.json") as fd:
#     test_qa_pair=json.load(fd) #list[{"unique_id":str,"question":str,"answer":str,"keywords":list[str]}]
# answer_to_keywords={}
# for item in test_qa_pair:
#     answer_to_keywords[item["answer"]]=item["keywords"]
#
# cnt=0
# for item in train_qa_pair:
#     answer=item["answer"]
#     if answer in answer_to_keywords:
#         item["keywords"]=answer_to_keywords[answer]
#         cnt+=1
#     else:
#         item["keywords"]=[]
#
# print("补全关键词数：",cnt)
# with open("data/qa_pairs/train_qa_pair.json","w") as fd:
#     fd.write(json.dumps(train_qa_pair,ensure_ascii=False,indent=2))

# # 2.补全了 3070条关键词，剩下 3960条没有补全关键词,先提取出这些 answer，然后去重，然后调用大模型生成关键词，最后再把这些关键词补全到 train_qa_pair_with_keywords.json中
# with open("data/qa_pairs/train_qa_pair.json") as fd:
#     train_qa_pair=json.load(fd)
# unique_answer=[]
# for item in train_qa_pair:
#     if not item["keywords"] and item["answer"]!="无答案":
#         unique_answer.append(item["answer"])
# print(len(unique_answer))
# unique_answer=set(unique_answer)
# print("待生成关键词的 unique answer 数：",len(unique_answer))
#
#
# #并发调用大模型来生成关键词
# answer_to_keywords={}
# with ThreadPoolExecutor(max_workers=40) as executor:
#     future_to_answer = {executor.submit(chat, KEYWORDS_PROMPT_TPL.replace("{{document}}",answer),3,True): answer
#                         for answer in unique_answer}
#     for f in tqdm(as_completed(future_to_answer),total=len(future_to_answer),desc="生成关键词中"):
#         answer=future_to_answer[f]
#         try:
#             keywords=f.result().strip()
#         except Exception as e:
#             print(f"error:{e} in answer:{answer}")
#             continue
#         if keywords:
#             keywords=json.loads(keywords)
#             keywords=[item for item in keywords if item!="Model 3"]
#             answer_to_keywords[answer]=keywords
#         else:
#             answer_to_keywords[answer]=[]
#
# with open("data/qa_pairs/train_qa_pair.json") as fd:
#     train_qa_pair=json.load(fd)
#     for item in train_qa_pair:
#         answer=item["answer"]
#         if not item["keywords"] and answer in answer_to_keywords:
#             item["keywords"]=answer_to_keywords[answer]
# with open("data/qa_pairs/train_qa_pair.json","w") as fd:
#     fd.write(json.dumps(train_qa_pair,ensure_ascii=False,indent=2))

# 3.对训练数据 train_data和测试数据 test_data进行筛选，首先第一步是根据 train_qa_pair_with_keywords.json中每个问题的关键词,去 train_data的 context 中找出关键词含量低于0.8的，然后交由大模型来二次筛选
# with open("data/qa_pairs/train_qa_pair.json") as fd:
#     train_qa_pair=json.load(fd)
#     question_to_keywords={}
#     question_to_answer={}
#     for item in train_qa_pair:
#         question_to_keywords[item["question"].strip()]=item["keywords"]
#         question_to_answer[item["question"].strip()]=item["answer"]
# with open("data/qa_pairs/train_data.json") as fd:
#     train_data=[json.loads(line) for line in fd]
#
# #筛选出需要处理的 query、context和 answer对
# to_be_judged_data=[]
#
# cnt1,cnt2=0,0
# for item in train_data:
#     context=''.join(item["merged_docs"])
#     query=item["query"].strip()
#     keywords=question_to_keywords[query]
#     answer=question_to_answer[query]
#     if keywords and answer!="无答案":
#         score=len([kw for kw in keywords if kw in context])/len(keywords)
#         if score<0.8:
#             cnt1+=1
#             to_be_judged_data.append([query,context,answer])
#     elif answer!="无答案":
#         cnt2+=1
#         to_be_judged_data.append([query, context, answer])
# print("关键词含量低于0.6的数量：",cnt1)
# print("没有关键词的数量：",cnt2)
# print("总共数量:",cnt1+cnt2,"百分比",(cnt1+cnt2)/len(train_data))
#
#
# #并发调用大模型来筛选这些 query、context和 answer对
# illegal_queries=[]
# error_queries=[]
#
# to_be_judged_data_groups=[list(d) for d in batched(to_be_judged_data,200)]
# for i,group in enumerate(to_be_judged_data_groups):
#     client=llm_client if i%2==0 else llm_client2
#     print("Use client:",i%2+1)
#     with ThreadPoolExecutor(max_workers=20) as ex:
#         future_to_res={ex.submit(chat,JUDGE_PROMPT_TPL.format(question=query,reference_answer=answer,context=context),2,True,client=client):query for query,context,answer in group}
#         for f in tqdm(as_completed(future_to_res),total=len(future_to_res)):
#             query=future_to_res[f]
#             try:
#                 res=f.result().strip()
#             except Exception as e:
#                 print(f"error:{e} in query:{query}")
#                 error_queries.append(query)
#                 continue
#             if res in("0",0):
#                 illegal_queries.append(query)
# # print("需要筛掉的数据条数：",len(illegal_queries))
# # with open("data/filtered_data/illegal_queries.json","w") as fd:
# #     json.dump(illegal_queries,fd,ensure_ascii=False,indent=2)
#
# print("处理失败的数据条数：",len(error_queries))
# with open("data/filtered_data/error_queries.json","w") as fd:
#     json.dump(error_queries,fd,ensure_ascii=False,indent=2)


#对测试数据
# with open("data/qa_pairs/test_qa_pair.json") as fd:
#     train_qa_pair=json.load(fd)
#     question_to_keywords={}
#     question_to_answer={}
#     for item in train_qa_pair:
#         question_to_keywords[item["question"].strip()]=item["keywords"]
#         question_to_answer[item["question"].strip()]=item["answer"]
# with open("data/qa_pairs/test_data.json") as fd:
#     train_data=[json.loads(line) for line in fd]
#
# #筛选出需要处理的 query、context和 answer对
# to_be_judged_data=[]
#
# cnt1,cnt2=0,0
# for item in train_data:
#     context=''.join(item["merged_docs"])
#     query=item["query"].strip()
#     keywords=question_to_keywords[query]
#     answer=question_to_answer[query]
#     if keywords and answer!="无答案":
#         score=len([kw for kw in keywords if kw in context])/len(keywords)
#         if score<0.8:
#             cnt1+=1
#             to_be_judged_data.append([query,context,answer])
#     elif answer!="无答案":
#         cnt2+=1
#         to_be_judged_data.append([query, context, answer])
# print("关键词含量低于0.8的数量：",cnt1)
# print("没有关键词的数量：",cnt2)
# print("总共数量:",cnt1+cnt2,"百分比",(cnt1+cnt2)/len(train_data))
#
#
# #并发调用大模型来筛选这些 query、context和 answer对
# illegal_queries=[]
# error_queries=[]
#
# to_be_judged_data_groups=[list(d) for d in batched(to_be_judged_data,200)]
# for i,group in enumerate(to_be_judged_data_groups):
#     client=llm_client if i%2==0 else llm_client2
#     print("Use client:",i%2+1)
#     with ThreadPoolExecutor(max_workers=20) as ex:
#         future_to_res={ex.submit(chat,JUDGE_PROMPT_TPL.format(question=query,reference_answer=answer,context=context),2,True,client=client):query for query,context,answer in group}
#         for f in tqdm(as_completed(future_to_res),total=len(future_to_res)):
#             query=future_to_res[f]
#             try:
#                 res=f.result().strip()
#             except Exception as e:
#                 print(f"error:{e} in query:{query}")
#                 error_queries.append(query)
#                 continue
#             if res in("0",0):
#                 illegal_queries.append(query)
# print("需要筛掉的数据条数：",len(illegal_queries))
# with open("data/filtered_data/illegal_queries_test.json","w") as fd:
#     json.dump(illegal_queries,fd,ensure_ascii=False,indent=2)
#
# print("处理失败的数据条数：",len(error_queries))
# with open("data/filtered_data/error_queries_test.json","w") as fd:
#     json.dump(error_queries,fd,ensure_ascii=False,indent=2)


#重新处理失败的数据
# question_to_answer={}
# question_to_context={}
# with open("data/filtered_data/error_queries.json") as fd:
#     error_queries=json.load(fd)
# with open("data/qa_pairs/train_data.json") as fd:
#     for line in fd:
#         info=json.loads(line)
#         query=info["query"].strip()
#         context=info["context"]
#         question_to_context[query]=context
#
# with open("data/qa_pairs/train_qa_pair.json") as fd:
#     train_qa_pair=json.load(fd)
#     for item in train_qa_pair:
#         question_to_answer[item["question"].strip()]=item["answer"]
#
# to_be_judged_data=[]
# for q in error_queries:
#     q=q.strip()
#     to_be_judged_data.append([q,question_to_context[q],question_to_answer[q]])
#
# for query,context,answer in to_be_judged_data:
#     res=chat(JUDGE_PROMPT_TPL.format(question=query,reference_answer=answer,context=context),2,True)
#     print("query:",query,"res:",res)
#
#     print("res type:",type(res))
#
#     if res in ("0",0):
#         with open("data/filtered_data/illegal_queries.json") as fd:
#             illegal_queries=json.load(fd)
#         illegal_queries.append(query)
#
# with open("data/filtered_data/illegal_queries.json","w") as fd:
#     json.dump(illegal_queries,fd,ensure_ascii=False,indent=2)

# 从 train_data.json和 test_data.json中剔除不合适的数据条
# with open("data/filtered_data/illegal_queries.json") as fd:
#     illegal_queries=set(json.load(fd))
# with open("data/qa_pairs/train_data.json") as fd:
#     train_data=[json.loads(line) for line in fd]
#
# print("剔除前数据条数：",len(train_data))
# print("待剔除数据条数：",len(illegal_queries))
# cnt=0
# with open("data/qa_pairs/train_data_clean.json","w") as fd:
#     for item in train_data:
#         query=item["query"].strip()
#         if query not in illegal_queries:
#             cnt+=1
#             fd.write(json.dumps(item,ensure_ascii=False)+"\n")
# print("剔除后数据条数：",cnt)

# with open("data/filtered_data/illegal_queries_test.json") as fd:
#     illegal_queries=set(json.load(fd))
# with open("data/qa_pairs/test_data.json") as fd:
#     train_data=[json.loads(line) for line in fd]
#
# print("剔除前数据条数：",len(train_data))
# print("待剔除数据条数：",len(illegal_queries))
# cnt=0
# with open("data/qa_pairs/test_data_clean.json","w") as fd:
#     for item in train_data:
#         query=item["query"].strip()
#         if query not in illegal_queries:
#             cnt+=1
#             fd.write(json.dumps(item,ensure_ascii=False)+"\n")
# print("剔除后数据条数：",cnt)






