"""
多轮对话Chain - 支持三种模式
- generate: 单轮模板，检索RAG参考诗句
- translate: 单轮模板，不用RAG
- normal: 多轮对话，使用历史记录
"""
from typing import List, Tuple
from ..llm import llm_instance
from ..retriever import retriever_instance
from ..memory import history_manager


class ConversationChain:
    def __init__(self):
        import yaml
        import os
        config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config', 'config.yaml')
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)

    def chat(self, query: str, session_id: str, mode: str = "generate") -> Tuple[str, List, str]:
        retrieved_docs = []

        if mode == "generate":
            retrieved_docs = retriever_instance.retrieve_with_rerank(query, rerank_top_n=self.config.get('RERANK_TOP_N', 5))
            context = self._format_docs(retrieved_docs)
            prompt_text = f"请根据以下现代汉语解释，创作一首符合描述的古诗：{query}\n参考诗句：{context}"
            response = llm_instance.chat(prompt_text)
            response = self._clean_response(response)

        elif mode == "translate":
            prompt_text = f"请翻译以下古诗为英文:{query}"
            response = llm_instance.chat(prompt_text)
            response = self._clean_response(response)

        else:
            history_msgs = history_manager.get_messages(session_id)
            messages = self._build_conversation_messages(history_msgs, query)
            response = llm_instance.chat_with_messages(messages)
            response = self._clean_response(response)
            retrieved_docs = []

        history_manager.add_user_message(session_id, query)
        history_manager.add_ai_message(session_id, response)

        return response, retrieved_docs, mode

    def _build_conversation_messages(self, history_msgs: list, current_input: str) -> list:
        from langchain_core.messages import HumanMessage, AIMessage
        max_history = self.config.get('MAX_HISTORY', 10)
        recent_history = history_msgs[-max_history:] if len(history_msgs) > max_history else history_msgs

        messages = []
        for msg in recent_history:
            if isinstance(msg, HumanMessage):
                messages.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                messages.append({"role": "assistant", "content": msg.content})
        messages.append({"role": "user", "content": current_input})
        return messages

    def _format_docs(self, docs) -> str:
        if not docs:
            return "暂无相关诗句"
        lines = []
        for i, doc in enumerate(docs):
            content = doc.page_content if hasattr(doc, 'page_content') else doc.get('content', doc)
            lines.append(f"{i+1}. {content}")
        return "\n".join(lines)

    def _clean_response(self, response: str) -> str:
        import re
        match = re.search(r'\nuser\n', response)
        if match:
            response = response[:match.start()]
            response = re.sub(r'^(?:user|assistant|system)\s*:\s*', '', response, flags=re.MULTILINE)
        response = re.sub(r'<\|im_start\|>(?:user|assistant|system)\s*[\s\S]*?<\|im_end\|>', '', response)
        response = re.sub(r'(?:^|\n)\s*(?:user|User|USER|assistant|Assistant|ASSISTANT|ai|AI|Ai|system|System)\s*:\s*', '', response)
        response = re.sub(r'<\|im_end\|>', '', response)
        response = re.sub(r'<\|im_start\|>', '', response)
        response = re.sub(r'\n{3,}', '\n\n', response)
        return response.strip()


conversation_chain_instance = ConversationChain()
