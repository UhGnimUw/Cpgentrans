"""
集成检索器 - 多路召回 + RRF排序
"""
import os
import requests
from typing import List
import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document
from .bm25_retriever import create_bm25_retriever


class EnsembleRetriever:
    """多路召回 + RRF排序"""

    def __init__(self, retrievers: List, weights: List[float] = None, k: int = 60):
        self.retrievers = retrievers
        self.weights = weights or [1.0] * len(retrievers)
        self.k = k

    def invoke(self, query: str) -> List[Document]:
        doc_lists = []
        for retriever in self.retrievers:
            docs = retriever._get_relevant_documents(query)
            for doc in docs:
                if not hasattr(doc, 'metadata') or doc.metadata is None:
                    doc.metadata = {}
            doc_lists.append(docs)
        return self._rrf_merge(doc_lists)

    def invoke_with_sources(self, query: str) -> tuple:
        """返回分组结果: (bm25, vector, merged)"""
        doc_lists = []
        for i, retriever in enumerate(self.retrievers):
            docs = retriever._get_relevant_documents(query)
            source_name = "bm25" if i == 0 else "vector"
            for doc in docs:
                if not hasattr(doc, 'metadata') or doc.metadata is None:
                    doc.metadata = {}
                doc.metadata["_retriever_source"] = source_name
            doc_lists.append(docs)
        merged = self._rrf_merge(doc_lists)
        return doc_lists[0], doc_lists[1], merged

    def _rrf_merge(self, doc_lists: List[List[Document]]) -> List[Document]:
        content_to_info = {}
        for retriever_idx, docs in enumerate(doc_lists):
            weight = self.weights[retriever_idx] if retriever_idx < len(self.weights) else 1.0
            for rank, doc in enumerate(docs):
                content = doc.page_content
                if content not in content_to_info:
                    content_to_info[content] = {"doc": doc, "rrf_score": 0.0}
                content_to_info[content]["rrf_score"] += weight * (1.0 / (self.k + rank))
        sorted_docs = sorted(content_to_info.values(), key=lambda x: x["rrf_score"], reverse=True)
        return [info["doc"] for info in sorted_docs]


class ChromaRetriever:
    def __init__(self, top_k: int = None):
        import yaml
        config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'config', 'config.yaml')
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        self.top_k = top_k if top_k is not None else config.get('CHROMA_TOP_K', 20)
        self.embedding_url = config.get('EMBEDDING_BASE_URL', 'http://localhost:8988')
        chroma_db_cfg = config.get('CHROMA_DB_PATH', '../chroma_db')
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        if os.path.isabs(chroma_db_cfg):
            self.chroma_path = chroma_db_cfg
        else:
            self.chroma_path = os.path.normpath(os.path.join(project_root, chroma_db_cfg))
        self.collection_name = config.get('CHROMA_COLLECTION_NAME', 'poetry')
        self._init_chroma()

    def _init_chroma(self):
        self.chroma_client = chromadb.PersistentClient(
            path=self.chroma_path,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.chroma_client.get_collection(self.collection_name)

    def invoke(self, query: str) -> List[Document]:
        return self._get_relevant_documents(query)

    def _get_relevant_documents(self, query: str) -> List[Document]:
        try:
            embed_response = requests.post(
                f"{self.embedding_url}/embeddings",
                json={"model": "bge-m3", "input": [query]},
                timeout=30
            )
            query_embedding = embed_response.json()["data"][0]["embedding"]
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=self.top_k
            )
            docs = []
            if results and results.get('documents'):
                for i, doc in enumerate(results['documents'][0]):
                    docs.append(Document(
                        page_content=doc,
                        metadata=results.get('metadatas', [[{}]])[0][i] if results.get('metadatas') else {}
                    ))
            return docs
        except Exception as e:
            print(f"Chroma检索失败: {e}")
            return []


def create_ensemble_retriever(vector_k: int = None, bm25_k: int = None, weights: list = None, rrf_k: int = None):
    import yaml
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        'config', 'config.yaml'
    )
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    if vector_k is None:
        vector_k = config.get('ENSEMBLE_VECTOR_K', 20)
    if bm25_k is None:
        bm25_k = config.get('ENSEMBLE_BM25_K', 20)
    if rrf_k is None:
        rrf_k = config.get('ENSEMBLE_RRF_K', 60)

    project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    cache_path = config.get('BM25_CACHE_PATH', '')
    if cache_path:
        if not os.path.isabs(cache_path):
            cache_path = os.path.normpath(os.path.join(project_root, cache_path))

    data_path = config.get('BM25_DATA_PATH', '')
    if data_path:
        if not os.path.isabs(data_path):
            data_path = os.path.normpath(os.path.join(project_root, data_path))
        if os.path.isdir(data_path):
            data_path = os.path.join(data_path, 'train.json')

    vector_retriever = ChromaRetriever(top_k=vector_k)
    bm25_retriever = create_bm25_retriever(k=bm25_k, data_path=data_path, cache_path=cache_path)

    if weights is None:
        weights = config.get('ENSEMBLE_WEIGHTS', [0.5, 0.5])

    ensemble = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=weights,
        k=rrf_k
    )
    return ensemble


ensemble_retriever_instance = None


def get_ensemble_retriever():
    global ensemble_retriever_instance
    if ensemble_retriever_instance is None:
        ensemble_retriever_instance = create_ensemble_retriever()
    return ensemble_retriever_instance
