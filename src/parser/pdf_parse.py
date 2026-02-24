import copy
import re
import fitz
import hashlib
import tiktoken
from tqdm import tqdm
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymongo.collection import Collection

from src import constant
from src.fields.manual_images import ManualImages
from src.fields.manual_info_mongo import ManualInfo
import src.parser.image_handler as image_handler
from src.client.semantic_chunk_client import request_semantic_chunk
from src.client.mongodb_config import MongoConfig

# 全局配置
_page_clip = 50  # 截断页尾
_min_filter_pages = 4
_max_filter_pages = 247
_max_parent_size = 512
_semantic_group_size = 10
file_path = constant.pdf_path

_chunk_size = 256
_chunk_overlap = 50

encoding = tiktoken.get_encoding("cl100k_base")
manual_text_collection: Collection = MongoConfig.get_collection("manual_text")
manual_text_collection.create_index("unique_id", unique=True)

# ===== TextSplitter 设置 =====

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=_chunk_size,
    chunk_overlap=_chunk_overlap,
    separators=["\n\n", "\n"],
    length_function=lambda text: len(encoding.encode(text))
)


# ===== 文本预处理部分 =====

def sentence_split(text: str) -> list[str]:
    """按中/英文标点切分句子"""
    sentences = re.split(r'(?<=[。\n\t])+', text.strip())
    return [s.strip() for s in sentences if s.strip()]


def load_pdf() -> list[Document]:
    """每页一个Document,包括 page_content和 metadata"""
    with fitz.open(file_path) as pdf:
        raw_docs = []

        for page_num in tqdm(range(len(pdf))):
            # 过滤封面和目录
            if page_num < _min_filter_pages or page_num > _max_filter_pages:
                continue

            page = pdf.load_page(page_num)
            # 剪裁页尾
            crop = fitz.Rect(0, 0, page.rect.width, page.rect.height - _page_clip)
            # 提取文本和图片
            text = page.get_text(clip=crop)
            images = page.get_images(full=True)  # 这里的 images是一个列表，每个对象是一个元组，元组的第一个元素是 xref

            manual_images_list: list[dict] = []
            for img_index, img in enumerate(images):
                manual_image: ManualImages = image_handler.handle_image(img, img_index, page)
                if manual_image:
                    manual_images_list.append(manual_image.model_dump())

            if text.strip():
                unique_id = hashlib.md5(text.encode("utf-8")).hexdigest()
                metadata = {
                    "unique_id": unique_id,
                    "source": str(file_path),
                    "page": page_num -1,
                    "image_info": manual_images_list
                }

                raw_docs.append(Document(page_content=text, metadata=metadata))
    return raw_docs


def texts_split(raw_docs: list[Document]) -> list[Document]:
    """句子级 + 语义感知切分"""
    all_split_docs = []

    for doc in tqdm(raw_docs):

        # 语义切分
        grouped_chunks = request_semantic_chunk(doc.page_content, _semantic_group_size)

        # 父doc
        parent_docs: list[Document] = []
        for group in grouped_chunks:
            parent_id = hashlib.md5(group.encode('utf-8')).hexdigest()
            parent_metadata = copy.deepcopy(doc.metadata)
            parent_metadata["unique_id"] = parent_id
            parent_doc = Document(page_content=group, metadata=parent_metadata)
            parent_docs.append(parent_doc)
            if len(group) < _max_parent_size:
                all_split_docs.append(parent_doc)
        save2mongo(parent_docs)  # 把父文档保存在 Mongodb的集合里

        # 子 doc
        for chunk in parent_docs:
            split_docs = text_splitter.split_documents([chunk])
            reid_split_docs = []

            for child_doc in split_docs:
                if child_doc.page_content == chunk.page_content:
                    continue
                child_id = hashlib.md5(child_doc.page_content.encode("utf-8")).hexdigest()
                child_doc.metadata["unique_id"] = child_id
                child_doc.metadata["parent_id"] = chunk.metadata["unique_id"]
                reid_split_docs.append(child_doc)

            save2mongo(reid_split_docs)
            all_split_docs.extend(reid_split_docs)
    return all_split_docs


def save2mongo(split_docs):
    for doc in split_docs:
        # 从 metadata 中提取出关键参数
        metadata = doc.metadata
        unique_id = metadata.get("unique_id")
        if not unique_id:
            continue

        # 创建文档记录对象
        doc_record = ManualInfo(
            unique_id=unique_id,
            page_content=doc.page_content,
            metadata=metadata
        )

        # 入库
        manual_text_collection.update_one(
            {"unique_id": unique_id},
            {"$set": doc_record.model_dump()},
            upsert=True
        )
