"""
BM25检索器 - 使用LangChain Community BM25Retriever
"""
import json
import os
import pickle
import jieba
from typing import List, Any
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever


class BM25RetrieverWrapper:
    def __init__(self, retriever):
        self.retriever = retriever

    def _get_relevant_documents(self, query: str, run_manager: Any = None) -> List[Document]:
        return self.retriever._get_relevant_documents(query, run_manager=run_manager)

    def invoke(self, query: str) -> List[Document]:
        return self._get_relevant_documents(query)


def create_bm25_retriever(data_path: str = None, k: int = None, cache_path: str = None):
    import yaml
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'config', 'config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if k is None:
        k = config.get('BM25_K', 20)
    if cache_path is None:
        cache_path = os.path.join(os.path.dirname(__file__), 'bm25_cache.pkl')

    if os.path.isdir(cache_path):
        cache_path = os.path.join(cache_path, 'bm25_cache.pkl')

    if os.path.exists(cache_path):
        print(f"从缓存加载BM25检索器: {cache_path}")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    if data_path is None:
        data_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            'chinese-poetry', 'train.json'
        )

    with open(data_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    texts = [item['text1'] for item in data]
    metadatas = [{"index": i} for i in range(len(texts))]

    def chinese_tokenizer(text):
        return list(jieba.cut(text))

    retriever = BM25Retriever.from_texts(
        texts=texts,
        metadatas=metadatas,
        k=k,
        tokenizer=chinese_tokenizer
    )

    wrapped = BM25RetrieverWrapper(retriever)

    print(f"保存BM25检索器到缓存: {cache_path}")
    with open(cache_path, 'wb') as f:
        pickle.dump(wrapped, f)

    return wrapped
