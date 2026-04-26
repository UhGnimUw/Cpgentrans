"""
Embedding API服务 - 使用sentence-transformers部署bge-m3 (CPU模式)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import uvicorn
import yaml

config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config', 'config.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

MODEL_PATH = config.get('EMBEDDING_MODEL_PATH', 'YOUR_EMBEDDING_MODEL_PATH')
PORT = config.get('EMBEDDING_SERVER_PORT', 8988)

app = FastAPI(title="BGE-M3 Embedding API")
model = None


def load_model():
    global model
    from sentence_transformers import SentenceTransformer
    print(f"加载BGE-M3模型: {MODEL_PATH}")
    model = SentenceTransformer(MODEL_PATH, device="cpu")
    print(f"模型加载完成，服务端口: {PORT}")


class EmbeddingRequest(BaseModel):
    model: str
    input: List[str]


@app.post("/embeddings")
async def embeddings(request: EmbeddingRequest):
    embeddings_out = model.encode(request.input, convert_to_numpy=True)
    vectors = embeddings_out.tolist()
    return {
        "model": request.model,
        "data": [{"embedding": vec, "index": i} for i, vec in enumerate(vectors)]
    }


@app.get("/health")
async def health():
    return {"status": "ok", "model": "bge-m3"}


def main():
    load_model()
    print(f"启动Embedding API服务: http://0.0.0.0:{PORT}")
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")


if __name__ == "__main__":
    main()
