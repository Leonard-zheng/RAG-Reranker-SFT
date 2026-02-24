import re
from langchain_core.documents import Document
from src.config.settings import settings
from src.client.mongodb_config import MongoConfig

mongo_col_name = settings.mongo_collection_name
manual_collection = MongoConfig.get_collection(mongo_col_name)


# 合并两路召回的 Document 并根据 id去重，如果是子块就从 Mongodb 中取回父块，返回list[Document]
def merge_docs(docs1, docs2):
    merged_docs = []
    merged_ids = set()
    candidate_docs = docs1 + docs2
    for doc in candidate_docs:
        parent_id = doc.metadata.get("parent_id")
        if parent_id:
            parent_mg = manual_collection.find_one({"unique_id": parent_id})
            unique_id = parent_mg.get("unique_id")
            if unique_id and unique_id not in merged_ids:
                merged_ids.add(unique_id)
                parent_doc = Document(page_content=parent_mg["page_content"], metadata=parent_mg["metadata"])
                merged_docs.append(parent_doc)
        else:
            unique_id = doc.metadata.get("unique_id")
            if unique_id and unique_id not in merged_ids:
                merged_ids.add(unique_id)
                merged_docs.append(doc)
    return merged_docs


# 对带有答案和引用编号的response（格式为答案【1，2，...】） 进行后处理
def post_processing(response, docs):
    all_cities = re.findall(r"【(.*?)】", response)
    cites = []
    for cite in all_cities:
        # 清理多余的括号
        cite = re.sub(r"[{}【】]", "", cite)
        # 统一把英文逗号换成中文的
        cite = cite.replace(",", "，")
        cite = [int(k) for k in cite.split('，') if k.isdigit()]
        cites.extend(cite)
    cites = list(set(cites))
    # 去掉 response 里面的括号和引用
    answer = re.sub(r"【.*?】", "", response)
    answer = re.sub(r"[{}【】]", "", answer)

    related_images = []
    pages = []
    for index in cites:
        if index > len(docs):
            continue
        images = docs[index - 1].metadata["images_info"]
        pages.append(docs[index - 1].metadata["page"])
        for image in images:
            if image["title"]:
                related_images.append(image)
    pages = sorted(list(set(pages)))
    return {
        "answer": answer,
        "cite_pages": pages,
        "related_images": related_images
    }
