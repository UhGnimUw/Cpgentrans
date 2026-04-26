"""
对话历史管理 - 基于内存的ChatMessageHistory
"""
from typing import Dict, List
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage


class HistoryManager:
    def __init__(self):
        self._histories: Dict[str, List[BaseMessage]] = {}

    def get_messages(self, session_id: str) -> List[BaseMessage]:
        return self._histories.get(session_id, [])

    def get_messages_dict(self, session_id: str) -> List[Dict]:
        messages = self.get_messages(session_id)
        result = []
        for msg in messages:
            role = "human" if isinstance(msg, HumanMessage) else "ai"
            if isinstance(msg, SystemMessage):
                role = "system"
            result.append({"role": role, "content": msg.content})
        return result

    def add_user_message(self, session_id: str, content: str):
        if session_id not in self._histories:
            self._histories[session_id] = []
        self._histories[session_id].append(HumanMessage(content=content))

    def add_ai_message(self, session_id: str, content: str):
        if session_id not in self._histories:
            self._histories[session_id] = []
        self._histories[session_id].append(AIMessage(content=content))

    def clear_history(self, session_id: str):
        self._histories[session_id] = []


history_manager = HistoryManager()
