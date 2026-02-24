import requests
import pickle
import random

from src.constant import clean_docs_path
from src.config.settings import settings

URL = settings.semantic_chunk_url


def request_semantic_chunk(sentences: str, group_size: int)->list[str]:
    payload = {
        "sentences": sentences,
        "group_size": group_size
    }
    try:
        response = requests.post(
            URL,
            json=payload,
            timeout=20
        )
        response.raise_for_status()
        res = response.json()
        if not isinstance(res, dict):
            raise ValueError(f"Invalid response type: {type(res)}")
        chunks = res.get("chunks")
        if not isinstance(chunks, list) or not all(isinstance(x, str) for x in chunks):
            raise ValueError(f"Invalid response format: {res}")
    except Exception as e:
        print(f"call request_semantic_chunk failed: {e}")
        chunks = [sentences]
    return chunks


if __name__ == "__main__":
    # 随机抽取10个 doc 查看切分效果
    data = pickle.load(open(clean_docs_path, "rb"))
    index = random.sample(range(len(data)), 10)
    for idx in index:
        doc = data[idx].page_content
        res = request_semantic_chunk(doc, 10)
        print("=" * 100)
        for r in res:
            print(r)
            print("=" * 100)
