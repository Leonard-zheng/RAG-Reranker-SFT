"""全局单例连接管理，对外相当于“Milvus 数据层接口”。"""
from pymilvus import (
    MilvusClient,
    DataType,
    AnnSearchRequest,
    RRFRanker
)
from langchain_core.documents import Document

from src.constant import milvus_db_path

EMB_BATCH = 50
MAX_TEXT_LENGTH = 512
MAX_ID_LENGTH = 100
COL_NAME = "hybrid_bge_m3"


class MilvusConfig:
    _uri = str(milvus_db_path)
    _ranker = RRFRanker(k=60)
    _client = None

    @classmethod
    def initialize(cls):
        if cls._client is None:
            cls._client = MilvusClient(
                uri=cls._uri,
                grpc_options={
                    "grpc.keepalive_time_ms": 60000,
                    "grpc.keepalive_timeout_ms": 20000,
                    "grpc.keepalive_permit_without_calls": False,
                },
            )

    @classmethod
    def setup_collections(cls, dense_dim, recreate=True):
        """建立client、添加索引和创建集合"""
        client = cls._client
        schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field(field_name="unique_id", datatype=DataType.VARCHAR, max_length=MAX_ID_LENGTH, is_primary=True)
        schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=MAX_TEXT_LENGTH)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR),
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=dense_dim)

        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="sparse_vector",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP"
        )
        index_params.add_index(
            field_name="dense_vector",
            index_type="AUTOINDEX",
            metric_type="IP"
        )

        if recreate and client.has_collection(collection_name=COL_NAME):
            client.drop_collection(COL_NAME)

        client.create_collection(collection_name=COL_NAME, schema=schema, index_params=index_params)

    @staticmethod
    def sparse_row_to_dict(sparse_vector, row_idx: int) -> dict[int, float]:
        row = sparse_vector[row_idx: row_idx + 1]
        return {int(col): float(val) for col, val in zip(row.indices, row.data)}

    @classmethod
    def insert_docs(cls, docs: list[Document], sparse_vectors, dense_vectors):
        # 插入数据到 collection 中
        client = cls._client

        page_contents = [doc.page_content for doc in docs]
        unique_ids = [doc.metadata["unique_id"] for doc in docs]

        insert_count = 0

        # batch embedding插入
        for i in range(0, len(docs), EMB_BATCH):
            end = min(len(docs), i + EMB_BATCH)
            batched_entities = [
                {
                    "unique_id": unique_ids[k],
                    "text": page_contents[k],
                    "sparse_vector": cls.sparse_row_to_dict(sparse_vectors, k),
                    "dense_vector": dense_vectors[k].tolist()
                }
                for k in range(i, end)
            ]
            ret = client.insert(collection_name=COL_NAME, data=batched_entities)
            insert_count += ret["insert_count"]

        print(f"成功插入{insert_count}条数据")

    @classmethod
    def dense_search(cls, query_dense_embedding, limit):
        res = cls._client.search(
            collection_name=COL_NAME,
            data=query_dense_embedding,
            anns_field="dense_vector",
            search_params={"metric_type": "IP"},
            limit=limit,
            output_fields=["unique_id", "text"]
        )
        return res

    @classmethod
    def sparse_search(cls, query_sparse_embedding, limit):
        res = cls._client.search(
            collection_name=COL_NAME,
            data=query_sparse_embedding,
            anns_field="sparse_vector",
            search_params={"metric_type": "IP"},
            limit=limit,
            output_fields=["unique_id", "text"]
        )
        return res

    @classmethod
    def hybrid_search(cls, query_dense_embedding, query_sparse_embedding, limit=10):
        dense_req = AnnSearchRequest(
            data=query_dense_embedding,
            anns_field="dense_vector",
            param={"metric_type": "IP", "params": {}},
            limit=limit,
        )
        sparse_req = AnnSearchRequest(
            data=query_sparse_embedding,
            anns_field="sparse_vector",
            param={"metric_type": "IP", "params": {}},
            limit=limit,
        )

        res = cls._client.hybrid_search(
            collection_name=COL_NAME,
            reqs=[dense_req, sparse_req],
            ranker=cls._ranker,
            limit=limit,
            output_fields=["unique_id", "text"]
        )
        return res

    @classmethod
    def close(cls):
        if cls._client:
            cls._client.close()
        cls._client = None


MilvusConfig.initialize()
