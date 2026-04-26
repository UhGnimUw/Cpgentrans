"""
Agent API服务 - 使用LangChain管理RAG组件
"""
import os
import sys
import logging

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.insert(0, project_root)
sys.path.insert(0, script_dir)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import uvicorn
import uuid

from agent.chains import conversation_chain_instance
from agent.memory import history_manager

app = FastAPI(title="Agent API - 古诗词智能问答")


class ChatRequest(BaseModel):
    query: str
    session_id: str = ""
    new_chat: bool = False
    mode: str = "generate"


class ChatResponse(BaseModel):
    session_id: str
    response: str
    retrieved: List[dict]
    history_count: int
    intent: str = "normal"


@app.get("/health")
async def health():
    return {"status": "ok", "model": "Agent"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="查询内容不能为空")

    if request.new_chat or not request.session_id:
        session_id = str(uuid.uuid4())
        history_manager.clear_history(session_id)
    else:
        session_id = request.session_id

    try:
        response, retrieved_docs, intent = conversation_chain_instance.chat(
            query=request.query,
            session_id=session_id,
            mode=request.mode
        )

        retrieved = []
        for doc in retrieved_docs:
            if isinstance(doc, dict):
                retrieved.append({"content": doc.get("content", ""), "metadata": doc.get("metadata", {})})
            else:
                retrieved.append({"content": getattr(doc, "page_content", ""), "metadata": getattr(doc, "metadata", {})})

        history = history_manager.get_messages_dict(session_id)
        history_count = len([m for m in history if m['role'] == 'human'])

        return ChatResponse(
            session_id=session_id,
            response=response,
            retrieved=retrieved,
            history_count=history_count,
            intent=intent
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/history")
async def get_history(session_id: str):
    try:
        history = history_manager.get_messages_dict(session_id)
        return {"session_id": session_id, "history": history}
    except Exception as e:
        return {"error": str(e)}


@app.post("/api/clear")
async def clear_history(session_id: str):
    try:
        history_manager.clear_history(session_id)
        return {"status": "ok"}
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)
