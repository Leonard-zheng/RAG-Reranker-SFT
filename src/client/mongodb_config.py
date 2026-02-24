"""
做一个“MongoDB 连接管理器”
- 从环境变量中读取
"""
from pprint import pprint
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure,ConfigurationError
import hashlib

from src.constant import test_doc_path
from src.config.settings import settings
from src.fields.manual_info_mongo import ManualInfo


class MongoConfig:
    #默认配置
    _host = settings.mongo_host
    _port = settings.mongo_port
    _db_name = settings.mongo_db_name
    _username = settings.mongo_username
    _password = settings.mongo_password
    _auth_source = settings.mongo_auth_source

    #连接参数
    _max_pool_size = settings.mongo_max_pool_size
    _connect_timeout = settings.mongo_connect_timeout_ms
    _socket_timeout = settings.mongo_socket_timeout_ms

    #单例模式
    _client=None
    _db=None

    #构建连接 URI：_build_connection_uri
    @classmethod
    def _build_connection_url(cls):
        if cls._username and cls._password:
            return f"mongodb://{cls._username}:{cls._password}@{cls._host}:{cls._port}/?authSource={cls._auth_source}"
        return f"mongodb://{cls._host}:{cls._port}"

    @classmethod
    def initialize(cls):
        """创建 client + ping 验证 + 选库"""
        if cls._client is None:
            try:
                cls._client=MongoClient(
                    cls._build_connection_url(),
                    maxPoolSize=cls._max_pool_size,
                    connectTimeoutMS=cls._connect_timeout,
                    socketTimeoutMS=cls._socket_timeout,
                    serverSelectionTimeoutMS=settings.mongo_server_selection_timeout_ms
                )
                #验证连接
                cls._client.admin.command("ping")
                cls._db=cls._client[cls._db_name]
                print("Successfully connected to MongoDB")

            except ConfigurationError as e:
                raise RuntimeError(f"MongoDB configuration error:{str(e)}")
            except ConnectionFailure as e:
                raise RuntimeError(f"Failed to connect to MongoDB:{str(e)}")
            except Exception as e:
                raise RuntimeError(f"Unexpected MongoDB connection error:{str(e)}")

    @classmethod
    def get_db(cls):
        """获取数据库实例"""
        if cls._client is None:
            cls.initialize()
        return cls._db

    @classmethod
    def get_collection(cls,collection_name):
        """获取集合实例"""
        return cls.get_db()[collection_name]

    @classmethod
    def close(cls):
        """关闭所有连接"""
        if cls._client:
            cls._client.close()
            cls._client=None
            cls._db=None
            print("MongoDB connection closed")

MongoConfig.initialize() #在模块加载时就执行，任何地方 import该文件都会初始化连接

if __name__=="__main__":
    #测试一下,创建集合及索引
    col= MongoConfig.get_collection("my_collection")
    col.drop()
    col.create_index("unique_id", unique=True)

    with test_doc_path.open("r") as f:
        texts = [k.strip() for k in f.readlines()]
    docs = []
    for text in texts:
        unique_id = hashlib.md5(text.encode("utf-8")).hexdigest()
        metadata = {"unique_id": unique_id}
        doc_record=ManualInfo(
            unique_id=unique_id,
            page_content=text,
            metadata=metadata
        )
        col.update_one(
            {"unique_id":unique_id},
            {"$set":doc_record.model_dump()},
            upsert=True
        )
    for record in col.find({}):
        pprint(record)
