"""
LLM模块 - 调用本地LoRA微调模型
"""
import os
import yaml
import re
import requests


class LLM:
    """大模型包装类"""

    def __init__(self):
        self.config = self._load_config()
        self.base_url = self.config['LLM_BASE_URL']
        self.api_key = self.config['LLM_API_KEY']
        self.model = self.config['LLM_MODEL']

    def _load_config(self):
        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'config',
            'config.yaml'
        )
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)

    def chat(self, prompt: str, system_prompt: str = "") -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat_with_messages(messages)

    def chat_with_messages(self, messages: list) -> str:
        try:
            payload = {
                "model": self.model,
                "messages": messages,
                "max_tokens": 150,
                "temperature": 0.1
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"].strip()
        except Exception as e:
            return f"LLM调用失败: {str(e)}"


llm_instance = LLM()
