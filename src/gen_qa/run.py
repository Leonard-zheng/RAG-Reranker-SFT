import re
import pickle
import random
import json
import hashlib
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from langchain_core.documents import Document

from src.constant import clean_docs_path, base_dir, split_docs_path
from src.client.llm_base_client import chat
from src.gen_qa.prompts import (
    CONTEXT_PROMPT_TPL,
    GENERALIZE_PROMPT_TPL,
    KEYWORDS_PROMPT_TPL,
    QA_QUALITY_PROMPT_TPL,
)

random.seed(42)

MINIMAL_CHUNK_SIZE = 100
MAX_WORKERS = 20
INPUT_PATH = clean_docs_path
QA_PATH = base_dir / "data/qa_pairs/qa_pair.json"
CHATS_PATH = base_dir / "data/ut/raw_general_chats.txt"
OUTPUT_PATH = base_dir / "data/qa_pairs/expand_qa_pair.json"
TRAIN_PATH = base_dir / "data/qa_pairs/train_qa_pair.json"
TEST_PATH = base_dir / "data/qa_pairs/test_qa_pair.json"
TEST_KEYWORDS_PATH = base_dir / "data/qa_pairs/test_keywords_pair.json"


def gen_qa(splitted_docs:list[Document], prompt_tmpl:str, qa_filename, expand=False):
    """按原顺序并发把结果写入文件"""

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        if expand:
            futures = {
                doc.page_content: ex.submit(chat, prompt_tmpl.replace("{{document}}", doc.page_content), 3, True)
                for doc in splitted_docs
            }
        else:
            futures = {
                doc.metadata["unique_id"]: ex.submit(chat, prompt_tmpl.replace("{{document}}", doc.page_content), 3,
                                                     True)
                for doc in splitted_docs if len(doc.page_content.replace("\n", "")) > MINIMAL_CHUNK_SIZE
            }
        with qa_filename.open("w", encoding="utf-8") as f:
            for unique_id in tqdm(futures):
                future = futures[unique_id]
                try:
                    result = future.result().strip()
                except Exception as e:
                    print(f"error:{e} in {unique_id}")
                    continue
                if not result:
                    continue

                # 这里返回的 result是 json 字符串形式
                item = {"unique_id": unique_id, "raw_resp": result.strip()}
                f.write(json.dumps(item, ensure_ascii=False) + '\n')


if __name__ == "__main__":
    # splitted_docs=pickle.load(INPUT_PATH.open("rb"))
    # print("待处理文件数:",len(splitted_docs))
    # print(splitted_docs[0])
    #
    # #生成 QA 对
    # gen_qa(splitted_docs,CONTEXT_PROMPT_TPL,QA_PATH)

    # 对原问题进行泛化
    # question_docs=[]
    # with QA_PATH.open("r") as fd:
    #     idx=0
    #     for line in fd:
    #         info=json.loads(line)
    #
    #         resp=json.loads(info["raw_resp"])
    #         for qa in resp:
    #             question_docs.append(Document(page_content=qa["question"],metadata={"unique_id":str(idx)}))
    #             idx+=1
    # print("待泛化问题数：",len(question_docs))
    # gen_qa(question_docs, GENERALIZE_PROMPT_TPL, OUTPUT_PATH, expand=True)

    qa_dict = {}
    with QA_PATH.open("r") as fd:
        for line in fd:
            info = json.loads(line)
            qa_dict[info["unique_id"]] = info

    # 拼接问题和其泛化对
    expand_qa_pairs = {}
    with OUTPUT_PATH.open("r") as fd:
        for line in fd:
            info = json.loads(line)
            question=info["unique_id"].strip()
            expanded_questions=info["raw_resp"].split("\n")
            expanded_questions=[re.sub(r"\d.\s?","",item).strip() for item in expanded_questions]
            expand_qa_pairs[question]=expanded_questions


    # 构建训练集和测试集数据
    train_qa_pairs = []
    test_qa_pairs = []
    for unique_id, info in qa_dict.items():
        resp = json.loads(info["raw_resp"])
        for qa in resp:
            question = qa["question"].strip()
            answer = qa["answer"].strip()
            expand_questions = [question] + expand_qa_pairs[question]
            for query in expand_questions:
                idx = hashlib.md5(query.encode('utf-8')).hexdigest()
                item = {
                    "unique_id": idx,
                    "question": query,
                    "answer": answer
                }
                if random.random() < 0.9:
                    train_qa_pairs.append(item)
                else:
                    test_qa_pairs.append(item)
    print("训练集 QA数：", len(train_qa_pairs), "测试集 QA 数:", len(test_qa_pairs))

    test_answer_docs = []
    unique_test_answers = set([item["answer"] for item in test_qa_pairs])
    for idx, answer in enumerate(unique_test_answers):
        test_answer_docs.append(Document(page_content=answer, metadata={"unique_id": str(idx)}))

    print("待抽取的关键词 docs 数：", len(test_answer_docs))

    # 抽取关键词
    gen_qa(test_answer_docs, KEYWORDS_PROMPT_TPL, TEST_KEYWORDS_PATH, expand=True)

    keywords_mapping = {}
    with TEST_KEYWORDS_PATH.open("r") as fd:
        for line in fd:
            info: dict[str:str] = json.loads(line)
            try:
                # 解析出关键词列表
                raw_resp: list[str] = json.loads(info["raw_resp"])
                keywords = [item for item in raw_resp if item != "Model 3"]
            except Exception as e:
                print("error:", e, "info:", info)
                keywords = []
            keywords_mapping[info["unique_id"]] = keywords

    # 把 keywords 插入到 test_qa_pairs中
    for info in test_qa_pairs:
        keywords = keywords_mapping[info["answer"]]
        info["keywords"] = keywords

    # 负样本
    chats_data = CHATS_PATH.open().readlines()
    chats_data: list[str] = [item.strip() for item in chats_data]

    random.seed(42)
    # 把负样本加入到训练集和测试集
    for line in chats_data:
        neg_sample = {
            "unique_id": hashlib.md5(line.encode("utf-8")).hexdigest(),
            "question": line,
            "answer": "无答案"
        }
        if random.random() < 0.95:
            train_qa_pairs.append(neg_sample)
        else:
            neg_sample["keywords"] = []
            test_qa_pairs.append(neg_sample)

    # 把训练集和测试集数据写入文件
    random.seed(42)
    with TRAIN_PATH.open("w") as fd:
        random.shuffle(train_qa_pairs)
        fd.write(json.dumps(train_qa_pairs, ensure_ascii=False, indent=2))
        print("训练集已写入：", str(TRAIN_PATH), "数据条数：", len(train_qa_pairs))

    random.seed(42)
    with TEST_PATH.open("w") as fd:
        random.shuffle(test_qa_pairs)
        fd.write(json.dumps(test_qa_pairs, ensure_ascii=False, indent=2))
        print("测试集已写入：", str(TEST_PATH), "数据条数：", len(test_qa_pairs))
