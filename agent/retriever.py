"""
检索模块 - 使用LangChain EnsembleRetriever多路召回
"""
from typing import List
from .bm25.ensemble_retriever import get_ensemble_retriever
from langchain_core.documents import Document


def log_retrieval_json(query: str, vector_results: List[Document], bm25_results: List[Document], rerank_results: List[Document]):
    """记录检索结果到JSON日志"""
    import os
    import json
    from datetime import datetime

    def docs_to_dict(docs: List[Document]) -> List[dict]:
        return [{"content": d.page_content, "metadata": d.metadata} for d in docs]

    log_data = {
        "timestamp": datetime.now().isoformat(),
        "service": "retrieval",
        "query": query,
        "vector_search": {"count": len(vector_results), "results": docs_to_dict(vector_results) if vector_results else []},
        "bm25_search": {"count": len(bm25_results), "results": docs_to_dict(bm25_results) if bm25_results else []},
        "rerank": {"count": len(rerank_results), "results": [{"content": d.page_content, "metadata": d.metadata} for d in rerank_results] if rerank_results else []}
    }

    log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs', 'json')
    os.makedirs(log_dir, exist_ok=True)
    filename = f"retrieval_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.json"
    filepath = os.path.join(log_dir, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)
    print(f"检索日志已写入: {filepath}")


class RetrieverWithRerank:
    def __init__(self):
        self.ensemble_retriever = get_ensemble_retriever()
        self.config = self._load_config()
        self.rerank_url = self.config.get('RERANK_BASE_URL', 'http://localhost:8987')

    def _load_config(self):
        import yaml
        import os
        config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config', 'config.yaml')
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def retrieve(self, query: str, top_k: int = 20) -> List:
        return self.ensemble_retriever.invoke(query)

    def retrieve_with_rerank(self, query: str, rerank_top_n: int = None, log_enabled: bool = True) -> List:
        if rerank_top_n is None:
            rerank_top_n = self.config.get('RERANK_TOP_N', 5)
        bm25_raw, vector_raw, candidates = self.ensemble_retriever.invoke_with_sources(query)

        if not candidates:
            if log_enabled:
                log_retrieval_json(query, vector_raw, bm25_raw, [])
            return []

        try:
            import requests
            rerank_response = requests.post(
                f"{self.rerank_url}/rerank",
                json={"model": self.config.get('RERANK_MODEL', 'bge-m3'), "query": query, "documents": [c.page_content for c in candidates], "top_n": rerank_top_n},
                timeout=self.config.get('RERANK_TIMEOUT', 30)
            )
            reranked = rerank_response.json().get("results", [])

            reranked_results = []
            for r in reranked:
                idx = r.get("index", 0)
                if idx < len(candidates):
                    doc = candidates[idx]
                    doc.metadata["rerank_score"] = r.get("relevance_score", 0)
                    reranked_results.append(doc)

            if log_enabled:
                log_retrieval_json(query, vector_raw, bm25_raw, reranked_results)

            return reranked_results[:rerank_top_n]
        except Exception as e:
            print(f"Rerank失败: {e}")
            if log_enabled:
                log_retrieval_json(query, vector_raw, bm25_raw, candidates[:rerank_top_n])
            return candidates[:rerank_top_n]


retriever_instance = RetrieverWithRerank()
