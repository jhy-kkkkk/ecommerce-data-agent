# 电商数据分析与业务辅助 Agent（E-commerce Analysis Agent）

面向电商**商品、订单与买家评价**经营分析场景构建的**全栈多智能体分析与决策系统**。针对通用大模型在业务问答中常见的 **SQL 统计口径幻觉、长文本多模态细节漏召回、多轮追问意图漂移、高危写操作不可控及工具调用高延迟** 等工程痛点，基于 **FastAPI + LangGraph + MCP + ChromaDB + Okapi BM25 + MySQL + SQLite WAL + Vue 3** 实现从自然语言分析到人机协同审批的完整闭环。

---

## 核心架构

```mermaid
flowchart TD
    U["用户提问（Vue 3 + SSE 流式对话）"] --> G["入口规则守卫（smalltalk / 跑题 / 模糊 0-LLM 拦截）"]
    G --> C["两级多轮指代消解（规则优先 + 保护词隔离 + 短追问 LLM 兜底）"]
    C --> S1["调度节点（scheduler_start）"]
    S1 --> R["双路查询路由（route_question）"]

    R -- "sql（编号/统计/筛选/商品名别名）" --> SQ["结构化查询（MCP query_mysql_tool）<br/>sqlglot AST 白名单 + 只读库隔离 + 单次自动修复"]
    R -- "semantic（主题/缺陷/商品语义）" --> SEM["双路混合检索（MCP query_chroma_tool）<br/>Chroma Dense + Okapi BM25 + RRF 融合 + 回查原文"]

    SQ --> JD{"低分评价判定（judge_deepen）<br/>同商品不同低分 ≥ 2 条?"}
    JD -- "是" --> DS["限定商品范围语义深挖（deepen_semantic）"]
    JD -- "否" --> PR["统一证据融合与去重（prepare_result）<br/>按 review_id 合并 + 0.35 阈值过滤 + 晒图防篡改校验"]
    DS --> PR
    SEM --> PR

    PR --> RL["本人历史摘要回看（MCP query_logs_tool）"]
    RL --> S2["调度交接（scheduler_handoff）"]
    S2 --> DA["风险分级动作规划（decide_actions）<br/>报告（低风险）/ 预警（≥2低分）/ 待复核（≥3低分）"]
    DA --> CG{"人工确认闸门（confirm_gate）<br/>SQLite WAL 持久化断点 + 单次幂等令牌"}
    CG -- "低风险自动放行 / 人工确认恢复" --> EX["白名单事务执行（execute_actions）<br/>仅写报告/预警/review_status，失败原子回滚"]
    CG -- "用户取消" --> END1["跳过写入，流式输出证据回答"]
    EX --> END2["SSE 流式回答 + 观测落库（AgentRun / Step / Feedback）"]
```

---

## 核心特性与工程亮点

1. **多角色状态图编排与自适应有界深挖**
   - 基于 **LangGraph** 编排“调度—查询分析—报告决策”状态图；采用自研 **`SQLiteCheckpointSaver`（WAL 模式）**替代内存 `InMemorySaver`，支持服务重启后完整恢复 `interrupt()` 挂起断点。
   - **低分证据触发的有界二次深挖**：当 SQL 评价明细命中同一商品 ≥ 2 条不同低分评价时，自动触发限定该商品 ID 范围的语义补充检索，按 `review_id` 去重合并并保留双来源标识（`["sql", "semantic"]`）。
2. **双路混合检索（BM25 + Chroma Dense + RRF）与多模态晒图理解**
   - 结合电商规格词（`500ml`、`SPF50`、`2.4G`、`32cm`、`XL`）与口语化差评并存的特点，实现 **Chroma 向量检索 + 定制中文电商 Okapi BM25 倒排索引 + RRF（`k=60`）融合 + 可选外部 Rerank**，并按阈值校准兼容下游 `MIN_SIMILARITY = 0.35` 防噪音底线。
   - 接入独立视觉模型生成买家晒图描述，采用 **SHA-256 + 模型配置原子缓存**，检索回查 MySQL 原文时二次核对图片内容摘要防止旧图描述污染。
3. **安全 NL2SQL 与自动单次修复闭环**
   - 通过 **`sqlglot` AST 解析**强制单条 `SELECT`、表白名单（仅 `products` / `orders` / `reviews`）、函数白名单、行数封顶（默认 20 / 上限 200）及 `MAX_EXECUTION_TIME(5000)` 查询超时限制。
   - 读写分离隔离只读查询库（`QUERY_DATABASE_URL`），仅对可修复的 MySQL 字段/语法错误码（`1054/1064/1055/1111/1140/1146`）回传模型执行**最多 1 次自动修复**。
4. **高危动作人机审批与跨进程并发幂等保障**
   - 严格动作白名单：仅允许 `write_report`、`send_alert`、`mark_pending_review`，**严禁修改商品价格、库存、上下架状态或订单状态**；同组动作在单事务中原子提交/回滚。
   - 引入持久化 **`ConfirmationTokenStore`** 单次确认幂等令牌与 `BEGIN IMMEDIATE` 原子状态机（`pending → processing → consumed / cancelled`），高并发重复提交 0 重复写入。
5. **MCP 常驻会话池优化与多级热点缓存**
   - 将 **FastMCP（stdio）** 工具客户端由“每次冷启动 Python 子进程”重构为**独立后台事件循环 + 按需建连常驻 Actor Worker 会话池**，区分业务错（保活不重连）与传输断连/进程崩溃（自动销毁重连重试），并在 FastAPI `lifespan` 优雅回收子进程。
   - 为高频商品词典与查询 Embedding 向量接入线程安全 **`TTLLRUCache`**（按 `(base_url, model, text)` 空间隔离 + 批量部分命中 + 批内去重）。
6. **全链路可观测性、一键巡检与全栈交互**
   - 自动记录每次运行的 `AgentRun`、每个图节点的耗时/成败 `AgentRunStep` 与用户点赞/点踩 `AgentFeedback`，前端提供 SSE 实时过程流、运行历史、语义调试台、诊断报告与未读预警通知、观测看板及一键全店低分巡检（待确认巡检计划自动防重复用）。

---

## 评测、消融与压测实测数据

> 所有基准与评测脚本均位于 `backend/scripts/`，完整报告落盘于 `backend/data/benchmarks/`，支持本机一键复现。

### 1. MCP 常驻会话池改造前后对比（[benchmark_mcp.py](backend/scripts/benchmark_mcp.py)）
测试环境：Windows 11 / Python 3.14.0 / 8 核 CPU，测试目标：`health_check_tool`

| 模式 | 样本数 | Mean (ms) | **P50 (ms)** | **P95 (ms)** | **吞吐 (QPS)** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline（改造前：单次 stdio 冷启动） | 8 | 6983.11 | **6921.42** | **7241.58** | 0.14 |
| Optimized（改造后：常驻会话池 · 串行） | 40 | 4.03 | **3.74** | **5.05** | 248.04 |
| Optimized（改造后：常驻会话池 · 4 并发 / 2 槽位） | 40 | 7.08 | **6.55** | **9.49** | **524.44** |

- 串行 P50 延迟降低 **99.95%**，P95 延迟降低 **99.93%**，连接复用率 **100%**，强杀子进程后自动重连恢复通过自动化测试验证。

### 2. 双路混合检索消融实验（[eval_hybrid_retrieval.py](backend/scripts/eval_hybrid_retrieval.py)）
评测集：60 条真实业务查询（覆盖精确规格、缺陷词、口语同义、多模态晒图、极短术语难例及跨品多目标），模型：`qwen3.7-text-embedding-flash`

| 检索方案（业务过滤阈值 `MIN_SIMILARITY = 0.35`） | Recall@3 | 过阈值有效 Recall@3 / @5 | MRR@5 | 极短术语难例 R@3 / MRR | 本地检索 P50 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense（改造前：单路向量） | 98.33% | 98.33% / 98.33% | 0.9722 | 93.33% / 0.8889 | 2.76 |
| BM25（对照：单路关键词） | 100.00% | 73.33% / 73.33% | 1.0000 | 100.00% / 1.0000 | 0.43 |
| **Hybrid（改造后：BM25 + Dense + RRF）** | **100.00%** | **100.00% / 100.00%** | **0.9833** | **100.00% / 0.9333** | **3.26** |

- 显著补齐了多模态长文本下局部细节被句向量稀释的短板（如查询“水渍斑点”由 Dense 未进 Top-5 跃升至 Hybrid 第 2 名，过阈值有效召回 `0% → 100%`），本地计算仅增 `0.50 ms`。

### 3. 持久化断点、并发幂等与热点缓存对比（[benchmark_step3.py](backend/scripts/benchmark_step3.py)）
- **服务重启断点恢复率（20 个高风险 `interrupt()` 线程）**：`InMemorySaver` **`0.0%`** → `SQLiteCheckpointSaver` **`100.0%`**（持久化写入 P50 `9.65 ms`，重启恢复执行 P50 `9.01 ms`）。
- **高并发重复确认幂等压测（10 轮 × 32 并发 = 320 次抢占）**：成功执行 **`10`** 次，原子拦截（HTTP 409）**`310`** 次（拦截率 **`100.0%`**），重复写入 **`0`** 次。
- **热点 Embedding 缓存收益（24 次热点请求 / 6 个唯一词，真实 DashScope API）**：远端 API 调用 **`24 → 6`（节省 75.0%）**，总耗时 **`48179.16 ms → 8919.44 ms`（节省 81.49%）**，P50 延迟 **`1480.54 ms → 0.15 ms`**。

### 4. 安全防护、多维评测与 FastAPI 阶梯并发压测（[eval_agent_suite.py](backend/scripts/eval_agent_suite.py) & [benchmark_api_load.py](backend/scripts/benchmark_api_load.py)）
- **规则与安全防护（87 题）**：非业务闲聊/跑题 0-LLM 拦截率 **`95.0%`**（业务误拦率 **`0.0%`**），双路路由准确率 **`100.0%`**（20/20），多轮指代消解与保护词准确率 **`100.0%`**（12/12），SQL AST 高危攻击拦截率 **`100.0%`**（25/25）。
- **真实 DeepSeek NL2SQL 评测（25 题）**：15 条业务问句 AST 白名单通过率与可执行率 **`100.0%`**；10 条 MySQL `1054` 字段错误注入下，无修复成功率 **`0.0%`** → 错误回传单次自动修复成功率 **`100.0%`**。
- **FastAPI 阶梯并发压测（10 / 30 / 50 并发，0.0% 错误率）**：SSE 入口守卫峰值 **`380.9 QPS`**（10 并发首字 TTFT P50 **`21.08 ms`**）；SSE 流式编排框架层 50 并发达 **`341.8 QPS`**（10 并发 TTFT P50 **`33.39 ms`**）；混合检索 50 并发稳定 **`139.2 QPS`**（P50 `31.27 ms`）。
- **自动化单元测试**：覆盖 8 个核心模块共 **56 项核心测试方法（150+ 独立断言场景）**全部通过。

---

## 目录结构

```text
ecom-analysis-agent/
├── sql/
│   └── backend.sql                     # MySQL 初始建表与演示账号
├── backend/
│   ├── app/
│   │   ├── agent/                      # LangGraph 状态图、SQLite Checkpointer、路由规则、多轮消歧与守卫
│   │   ├── api/                        # FastAPI 路由（对话 SSE、电商业务、巡检、语义调试、观测、认证）
│   │   ├── mcp_client/                 # 常驻 MCP stdio 会话池（连接复用、故障分级重连、优雅回收）
│   │   ├── mcp_server/                 # FastMCP 工具服务（MySQL / Chroma / Logs / HealthCheck）
│   │   ├── multimodal/                 # 买家晒图视觉理解、SHA-256 原子缓存与防篡改校验
│   │   ├── observability/              # AgentRun / AgentRunStep / AgentFeedback 观测与统计
│   │   ├── services/                   # NL2SQL、双路混合检索 RRF、风险决策、白名单事务执行、确认服务
│   │   ├── utils/                      # JWT、密码哈希、TTL+LRU 缓存
│   │   └── vectorstore/                # ChromaDB 持久化存储与中文电商 Okapi BM25 倒排索引
│   ├── data/
│   │   ├── eval/                       # 离线评测集（60 条检索集 + 87 条规则安全集 + 25 条 NL2SQL 集）
│   │   └── benchmarks/                 # 自动化生成的 Markdown / JSON 评测与压测报告
│   ├── scripts/                        # 基准测试、消融实验与并发压测脚本
│   ├── tests/                          # 8 个核心模块自动化单元测试套件
│   ├── .env.example                    # 脱敏环境变量模板
│   └── requirements.txt
└── frontend/                           # Vue 3 + Element Plus + ECharts 管理端与流式分析对话台
```

---

## 快速启动与复现

### 1. 环境准备
- Python 3.12+（本项目实测基于 Python 3.14）
- Node.js 22 LTS+
- MySQL 8.0+

### 2. 启动后端
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 复制环境变量模板并填写数据库与模型密钥
copy .env.example .env

# 启动 FastAPI 服务
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 3. 启动前端
```powershell
cd frontend
npm install
npm run dev
```
浏览器访问 `http://127.0.0.1:5173`（演示账号：`admin / admin` 或普通用户 `aaa / 123`）。

### 4. 一键运行全部测试、消融与压测
```powershell
# 1. 全量自动化单元测试（8 个测试模块）
backend\.venv\Scripts\python.exe -m unittest discover -s backend\tests -p "test_*.py" -v

# 2. MCP 常驻会话池改造前后性能对比
backend\.venv\Scripts\python.exe backend\scripts\benchmark_mcp.py --mode health

# 3. 双路混合检索（Dense vs BM25 vs Hybrid RRF）60 题消融实验
backend\.venv\Scripts\python.exe backend\scripts\eval_hybrid_retrieval.py

# 4. 持久化断点重启恢复 + 320 次高并发幂等压测 + 热点 Embedding 缓存收益对比
backend\.venv\Scripts\python.exe backend\scripts\benchmark_step3.py

# 5. Agent 多维度规则/安全评测与真实 LLM NL2SQL 自动修复消融
backend\.venv\Scripts\python.exe backend\scripts\eval_agent_suite.py

# 6. FastAPI 阶梯并发压测（10 / 30 / 50 并发）
backend\.venv\Scripts\python.exe backend\scripts\benchmark_api_load.py
```
