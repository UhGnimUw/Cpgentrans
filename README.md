# Chinese Poetry RAG System

中文诗词智能问答系统，基于LangChain + RAG多路召回架构。

## 功能特性

- **三种模式**: 生成古诗、翻译英诗、多轮对话
- **多路召回**: BM25 + 向量检索融合，RRF排序
- **重排rerank**: 提升检索相关性
- **LoRA微调**: 基于Qwen3.5-4B微调模型

## 架构

```
用户 → Web (9000) → Agent API (9001) → LangChain → LLM/VectorDB
```

## 目录结构

```
Cpgentrans/
├── config/              # 配置文件
├── web/                 # Flask前端
│   └── app.py          # Web服务
├── agent/               # LangChain Agent
│   ├── server.py      # FastAPI服务
│   ├── llm.py         # LLM封装
│   ├── retriever.py   # 检索器
│   ├── memory/         # 对话历史
│   ├── chains/        # 对话Chain
│   └── bm25/          # BM25 + 向量检索
├── model_server/       # 模型API服务
│   ├── embedding_server.py  # BGE-M3 (8988)
│   └── llm_server.py       # Qwen + LoRA (8989)
├── Tools/              # 工具脚本
│   └── load_poetry_to_chroma.py  # 数据向量化
└── chroma_db/          # 向量数据库
```

## 快速启动

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置
vim config/config.yaml

# 3. 向量化数据 (先启动embedding服务)
python Tools/load_poetry_to_chroma.py

# 4. 启动服务
# 终端1: LLM服务
python model_server/llm_server.py

# 终端2: Agent服务
python agent/server.py

# 终端3: Web服务
python web/app.py
```

## 服务端口

| 服务 | 端口 |
|------|------|
| Web UI | 9000 |
| Agent API | 9001 |
| Embedding API | 9002 |
| Rerank API | 9003 |
| LLM API | 9004 |

## API接口

### POST /api/chat

```json
{
  "query": "描写秋天的古诗",
  "session_id": "",
  "new_chat": true,
  "mode": "generate"
}
```

**mode选项**:
- `generate`: 根据描述生成古诗
- `translate`: 翻译古诗为英文
- `normal`: 多轮对话

## License

MIT
