# 中文诗词智能问答系统 (Chinese Poetry RAG System)

## 项目背景

本项目实现了一个完整的中文诗词垂直领域 RAG 智能问答系统，支持三种对话模式（古诗生成、古诗英译、多轮问答），底层采用 **BM25 + 向量检索双路召回 → RRF 融合排序 → Rerank 重排**的多阶段检索架构，LLM 侧基于 Qwen3.5-4B + LoRA 微调模型。项目从数据入库、向量检索、多路融合、服务化部署到自动化测试实现了完整链路，可作为同类垂直领域 RAG 系统的参考实现。

---

## 技术栈

| 层级 | 技术选型 | 说明 |
|------|---------|------|
| **前端** | Flask | 页面渲染 + 与 Agent API 的 HTTP 桥接 |
| **Agent 层** | FastAPI + LangChain | 统一 API 网关，session 管理 |
| **LLM** | Qwen3.5-4B + LoRA 微调 | 本地 transformers 加载，支持 PEFT |
| **Embedding** | BGE-M3 | Sentence-Transformer 部署，1024 维向量 |
| **Rerank** | BGE-Reranker | 候选文档二次排序 |
| **向量数据库** | ChromaDB (PersistentClient) | 本地持久化存储 |
| **全文检索** | BM25 + jieba 分词 | LangChain Community BM25Retriever |
| **融合排序** | RRF (Reciprocal Rank Fusion) | 加权排名融合，k=60 |
| **配置管理** | YAML + 环境变量展开 | `config.yaml` 统一管理 30+ 参数 |
| **部署** | Makefile + nohup 日志分流 | 服务启停、测试、状态检查 |

---

## 核心模块详解

### 1. 多路召回检索架构

**设计思路**：单一检索方式在垂直领域容易出现字面匹配好但语义差（或反之）的问题。通过 BM25 补充精确字面匹配、向量化补充语义相似性，再用 RRF 做融合，能在两者之间取得平衡。

**实现细节**：

```
query → BM25Retriever (jieba分词, k=20) ─┐
                                           ├→ RRF融合 (k=60) → ChromaRetriever (top_k=20) → 合并结果
     → ChromaRetriever (向量k=20)      ─┘
                                           └→ Rerank (top_n=5) → 最终结果
```

- **BM25Retriever**：基于 `langchain_community.retrievers.BM25Retriever`，分词器使用 jieba，结巴加载全量中文词典，对古诗文本文本进行精确字面匹配。k=20，命中结果后 pickle 序列化缓存至本地，避免重复初始化。
- **ChromaRetriever**：调用 Embedding API 获取 query 向量（1024 维），通过 `collection.query(query_embeddings=[...], n_results=top_k)` 检索。`anonymized_telemetry=False` 关闭 Chroma 遥测。
- **RRF 融合**：自定义 `_rrf_merge` 实现，公式 `score += weight * (1.0 / (k + rank))`，k=60 为 RRF 常数，权重可配（默认 [0.5, 0.5]）。去重逻辑以 `page_content` 为 key 合并相同文档，防止 BM25 和向量命中同一结果时被重复计入。
- **Rerank 层**：将 RRF 候选结果通过 rerank API 二次排序，仅取 top_n（默认 5）返回，显著提升最终相关性。rerank 失败时降级为 RRF 结果。
- **检索日志**：每次检索结果（含 query、BM25 结果、向量结果、rerank 结果）以 JSON 格式写入 `logs/json/` 目录，带时间戳和 source 标记，便于 bad case 分析。

**关键配置** (`config.yaml`)：
```yaml
ENSEMBLE_VECTOR_K: 20      # 向量检索取 top_k
ENSEMBLE_BM25_K: 20       # BM25 取 top_k
ENSEMBLE_WEIGHTS: [0.5, 0.5]  # 双路权重
ENSEMBLE_RRF_K: 60        # RRF 融合常数
RERANK_TOP_N: 5           # Rerank 最终返回数
CHROMA_TOP_K: 20          # Chroma 查询数
```

### 2. 三模式对话 Chain

**设计思路**：三种交互模式（generate / translate / normal）共用同一个 `ConversationChain` 类，通过 `mode` 参数分发，逻辑内聚便于维护。RAG 路径和纯生成路径在代码层面分离，translate 跳过 RAG 直接构造 prompt，实现零额外开销的快速翻译。

**实现细节**：

- **generate 模式**：`retrieve_with_rerank` → 格式化 RAG context → 拼接 prompt → LLM 生成。prompt 模板：`"请根据以下现代汉语解释，创作一首符合描述的古诗：{query}\n参考诗句：{context}"`
- **translate 模式**：跳过检索，直接构造 `f"请翻译以下古诗为英文:{query}"` 调用 LLM，响应延迟最低。
- **normal 模式**：读取 `HistoryManager` 中的 session 历史，截取最近 max_history（默认 10）条消息，通过 `chat_with_messages` 多轮对话，支持跨轮上下文理解。
- **响应清洗**：正则过滤 LLM 输出中可能混入的 `<|im_start|>`、`<|im_end|>`、对话标签等特殊 token，防止污染最终输出。
- **Session 管理**：`HistoryManager` 基于 `langchain_core.messages` 的 `HumanMessage`/`AIMessage` 封装，内存存储，`add_user_message` / `add_ai_message` 双向写入，支持 `clear_history`。

**关键配置**：
```yaml
MAX_HISTORY: 10      # 多轮对话最大历史条数
RERANK_TOP_N: 5     # generate 模式最终召回数
LLM_MAX_TOKENS: 150  # 生成最大 token 数
LLM_TEMPERATURE: 0.1  # 生成温度（偏低保证稳定性）
```

### 3. 服务化架构与 API 设计

**架构图**：
```
用户浏览器 (9000/TCP)
    ↓ HTTP
Flask Web (9000) ────── HTTP ────── FastAPI Agent (9001)
                                                │
                        ┌───────────────────────┼───────────────────────┐
                        ↓                       ↓                       ↓
                  LLM API (9004)       Embedding API (9002)     Rerank API (9003)
                  (Qwen+LoRA)          (BGE-M3)                (BGE-Reranker)
                        │                       │                       │
                        └───────────────────────┼───────────────────────┘
                                                ↓
                                         ChromaDB
                                       (向量 + 全文)
```

**各服务职责与实现**：

- **Web 服务 (Flask, 9000)**：提供页面渲染 (`/`)，代理 `/api/chat`、`/api/history`、`/api/clear` 三个接口至 Agent。所有超时、Agent URL 从 config.yaml 读取，Agent 不可达时返回结构化错误 JSON。
- **Agent 服务 (FastAPI, 9001)**：入口 `/api/chat` 接收 `query / session_id / new_chat / mode`，分发至 `ConversationChain`，返回 `session_id / response / retrieved / history_count`。`/api/history` 和 `/api/clear` 代理 `HistoryManager`。支持 `new_chat=true` 时自动生成 UUID 并清空历史。
- **LLM 服务 (FastAPI, 9004)**：实现 OpenAI 兼容的 `/v1/chat/completions` 和 `/v1/completions` 接口。`load_model()` 时判断 LoRA 目录是否存在且包含 `adapter*` 文件，动态决定是否加载 PEFT 权重。`tokenizer.apply_chat_template` 处理多轮消息格式。`device_map="auto"` 自动将模型分配至可用 GPU。
- **Embedding 服务 (FastAPI, 9002)**：加载 BGE-M3 至 CPU（`device="cpu"`），`model.encode` 向量化，通过 `/embeddings` 接口返回 OpenAI 兼容格式。
- **Rerank 服务 (外部/内部)**：接收 `(query, documents, top_n)`，返回按相关性排序的文档索引和分数。接口与 Agent 的 `retrieve_with_rerank` 解耦，可替换为 Voyage、Cohere 等商业服务。

**服务发现与配置联动**：所有服务间 URL 均通过 `config.yaml` 配置，无硬编码。API Key 通过 `${VAR_NAME}` 语法从环境变量读取，支持本地开发和云端部署切换。

### 4. 数据向量化与持久化

**`load_poetry_to_chroma.py` 实现**：

- 分批向量化：按 `BATCH_SIZE`（默认 128）分批调用 Embedding API，避免单次大请求超时
- 断点续传：`vectorize_progress.json` 记录已处理索引，程序中断后可通过 `resume=True` 从断点恢复
- Chroma 初始化：`client.delete_collection` + `client.create_collection` 确保每次为干净环境
- 健康检查：启动前验证 Embedding API 可达性，不可用时提前终止避免白跑

### 5. 工程化：配置中心化与敏感信息管理

**所有 30+ 参数均可配置**，分类：
- **服务端口**：`WEB_SERVER_PORT`、`AGENT_SERVER_PORT`、`EMBEDDING_SERVER_PORT`、`LLM_SERVER_PORT`
- **超时控制**：`LLM_TIMEOUT`(120s)、`EMBEDDING_TIMEOUT`(30s)、`RERANK_TIMEOUT`(30s)、`WEB_CHAT_TIMEOUT`(120s)
- **模型参数**：`LLM_TEMPERATURE`(0.1)、`LLM_MAX_TOKENS`(150)、`LLM_TOP_P`(0.9)
- **检索参数**：`ENSEMBLE_VECTOR_K`、`ENSEMBLE_BM25_K`、`ENSEMBLE_RRF_K`、`RERANK_TOP_N`
- **资源路径**：`BASE_MODEL_PATH`、`LORA_PATH`、`EMBEDDING_MODEL_PATH`、`BM25_DATA_PATH`

**环境变量展开**：`agent/llm.py` 在加载 config 后扫描所有 string 值，若符合 `${VAR_NAME}` 模式则替换为对应环境变量，实现敏感信息（如 API Key）与代码完全分离。

### 6. 部署与测试

**Makefile 任务**：
```
make start          # 启动 Web + Agent，日志写入 .log/{web,agent}.log
make stop           # 按 PID 文件停止，杀进程
make restart        # stop + start
make status         # pgrep 检查四类服务进程是否存在
make test N=5       # 运行 test/test_conversation.py，N 轮循环
make logs           # tail -n 10 查看两个服务的最近日志
make clean          # 停服务 + 清理 .log/*.log *.pid
```

**日志分流**：`nohup python ... > .log/{service}.log 2>&1 &`，进程 PID 写入 `.log/{service}.pid`，启动后自动 `tail -n 3` 展示最新日志行便于确认启动状态。

**测试脚本** (`test/test_conversation.py`)：
- 三模式各 5 条预设 prompt，覆盖 RAG 生成、翻译、多轮
- 支持任意轮次循环（`make test N=5` = 每模式 5 轮 × 5 prompt = 25 次请求）
- 每次请求记录 timestamp / mode / prompt / response / duration 至 `test/logs/test_YYYYMMDD.json`
- 汇总统计各模式成功率、平均耗时

---

## 项目成果

- **完整 RAG 闭环**：从数据清洗、向量化入库、多路检索、结果融合、Rerank 重排到 LLM 生成，全流程可运行
- **多路召回优势**：BM25 覆盖字面匹配、向量化覆盖语义相似性、RRF 融合平衡两侧、rerank 做最后相关性校准，四层设计相比单一向量检索在诗词领域召回质量更高
- **配置化零改动切换**：所有端口、超时、权重、路径、模型名均可通过修改 config.yaml 调整，无需改代码即可适配不同硬件环境或切换外部 API
- **环境变量安全保障**：API Key 等敏感信息通过 `${VAR}` 语法注入，不存在于任何配置文件中
- **可复用的工程框架**：Agent 服务 + 多路检索器 + 对话 Chain 的模块化设计，可迁移至其他垂直领域（古文、典籍、方言等），替换模型和数据即可快速冷启动
