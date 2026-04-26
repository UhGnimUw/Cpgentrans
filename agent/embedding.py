"""
Embedding模块 - 调用BGE-M3 embedding服务
"""
import os
import requests
from typing import List


class EmbeddingClient:
    def __init__(self):
        self.config = self._load_config()
        self.base_url = self.config.get('EMBEDDING_BASE_URL', 'http://localhost:8988')

    def _load_config(self):
        import yaml
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'config',
            'config.yaml'
        )
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def embed(self, texts: List[str]) -> List[List[float]]:
        try:
            response = requests.post(
                f"{self.base_url}/embeddings",
                json={"model": self.config.get('EMBEDDING_MODEL', 'bge-m3'), "input": texts},
                timeout=self.config.get('EMBEDDING_TIMEOUT', 30)
            )
            response.raise_for_status()
            result = response.json()
            return result.get("embeddings", [])
        except Exception as e:
            print(f"Embedding调用失败: {e}")
            dimension = self.config.get('EMBEDDING_DIMENSION', 1024)
            return [[0.0] * dimension for _ in texts]


embedding_instance = EmbeddingClient()
