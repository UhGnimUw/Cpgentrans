"""
Flask Web应用 - 前后端交互，调用Agent服务
"""
from flask import Flask, render_template, request, jsonify
import requests
import yaml
import os

app = Flask(__name__)

config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config', 'config.yaml')
with open(config_path, 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

AGENT_API_URL = config.get('WEB_AGENT_API_URL', 'http://localhost:5000')
CHAT_TIMEOUT = config.get('WEB_CHAT_TIMEOUT', 120)
HISTORY_TIMEOUT = config.get('WEB_HISTORY_TIMEOUT', 10)
SERVER_PORT = config.get('WEB_SERVER_PORT', 5001)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        query = data.get('query', '').strip()
        session_id = data.get('session_id', '')
        new_chat = data.get('new_chat', False)
        mode = data.get('mode', 'generate')

        if not query:
            return jsonify({'error': '查询内容不能为空'})

        rag_response = requests.post(
            f"{AGENT_API_URL}/api/chat",
            json={"query": query, "session_id": session_id, "new_chat": new_chat, "mode": mode},
            timeout=CHAT_TIMEOUT
        )
        rag_response.raise_for_status()
        return jsonify(rag_response.json())

    except requests.exceptions.ConnectionError:
        return jsonify({'error': 'Agent服务未启动'})
    except requests.exceptions.Timeout:
        return jsonify({'error': '响应超时'})
    except Exception as e:
        return jsonify({'error': str(e)})


@app.route('/api/history', methods=['GET'])
def get_history():
    session_id = request.args.get('session_id', '')
    try:
        rag_response = requests.get(f"{AGENT_API_URL}/api/history", params={"session_id": session_id}, timeout=HISTORY_TIMEOUT)
        rag_response.raise_for_status()
        return jsonify(rag_response.json())
    except Exception as e:
        return jsonify({'error': str(e)})


@app.route('/api/clear', methods=['POST'])
def clear():
    data = request.get_json()
    session_id = data.get('session_id', '')
    try:
        rag_response = requests.post(f"{AGENT_API_URL}/api/clear", json={"session_id": session_id}, timeout=HISTORY_TIMEOUT)
        rag_response.raise_for_status()
        return jsonify(rag_response.json())
    except Exception as e:
        return jsonify({'error': str(e)})


if __name__ == '__main__':
    print(f"古诗智能问答系统 - Web前端 (端口{SERVER_PORT})")
    app.run(host='0.0.0.0', port=SERVER_PORT, debug=True)
