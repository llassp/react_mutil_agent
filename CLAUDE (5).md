# Multi-Agent ReAct Framework — Claude Code 构建指南

## 项目目标

构建一个基于 ReAct（Reasoning + Acting）架构的多 Agent 协同系统，支持并行任务执行、上下文共享、消息队列、结构化日志、前端实时展示，以及 Agent 推理进度与 Token 用量的可视化 Dashboard。

---

## 技术选型

| 模块 | 技术 |
|------|------|
| 语言 | Python 3.11+ |
| Agent 框架 | 手写 ReAct 循环（不依赖 LangChain） |
| LLM 接入 | DeepSeek V3.2，通过 OpenAI SDK 兼容接口调用 |
| 异步并发 | `asyncio` + `asyncio.Queue` |
| 持久化 | SQLite（`aiosqlite`） |
| 日志 | `loguru` |
| 后端 API | `FastAPI` + SSE 流式推送 |
| 前端 | 原生 HTML + JS（EventSource）含实时 Dashboard |
| 依赖管理 | `uv` 或 `pip` + `requirements.txt` |

---

## DeepSeek V3.2 接入规格

### 客户端初始化

DeepSeek API 兼容 OpenAI SDK，统一使用 `openai.AsyncOpenAI`：

```python
from openai import AsyncOpenAI

client = AsyncOpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com",
)
```

### 模型选择策略

| 场景 | model 参数 | 说明 |
|------|-----------|------|
| 工具调用 / 任务拆分 / 结果合并 | `deepseek-chat` | 非思考模式，速度快，支持 function calling |
| 复杂推理 / 上下文摘要压缩 | `deepseek-reasoner` | 思考模式，输出额外 `reasoning_content` |

**默认使用 `deepseek-chat`**，在 `core/agent.py` 的 `_build_llm_kwargs()` 中统一控制模式切换。

### 思考模式（Thinking Mode）处理

当 `model="deepseek-reasoner"` 时，response 多出 `reasoning_content` 字段，必须单独处理：

```python
async def _call_llm(self, messages: list[dict], use_thinking: bool = False) -> LLMResponse:
    model = "deepseek-reasoner" if use_thinking else "deepseek-chat"
    response = await self.client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=4096,
        stream=False,
    )
    msg = response.choices[0].message
    return LLMResponse(
        content=msg.content or "",
        reasoning=getattr(msg, "reasoning_content", None),  # 思考模式专属
        usage=TokenUsage(
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            total_tokens=response.usage.total_tokens,
        )
    )
```

`reasoning_content` 用途：
- 实时推送到前端 Dashboard，展示在"Thinking"专栏
- 写入结构化日志
- **不得**传入下一轮对话的 messages，只传 `content`

### 工具调用（Function Calling）

DeepSeek V3.2 (`deepseek-chat`) 原生支持 OpenAI 格式的工具调用：

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema,  # JSON Schema 格式
        }
    }
    for tool in self.tools
]

response = await self.client.chat.completions.create(
    model="deepseek-chat",
    messages=messages,
    tools=tools,
    tool_choice="auto",
)
```

解析工具调用结果：

```python
msg = response.choices[0].message
if msg.tool_calls:
    for tc in msg.tool_calls:
        tool_name = tc.function.name
        tool_input = json.loads(tc.function.arguments)
        # 执行工具...
        # 将结果以 role="tool" 追加到 messages
        messages.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "content": observation,
        })
```

### Token 计数

DeepSeek API 每次响应都在 `response.usage` 返回精确 token 数，直接使用，无需估算：

```python
prompt_tokens = response.usage.prompt_tokens
completion_tokens = response.usage.completion_tokens
```

上下文压缩阈值基于 DeepSeek V3.2 的 **128k token 上下文窗口**（API 版）：

```python
MAX_CONTEXT_TOKENS = 128000
COMPRESS_THRESHOLD = 0.70   # 超过 89,600 tokens 时触发摘要
TOOL_RESULT_MAX_CHARS = 20000
```

### 流式输出

SSE 推送时使用流式接口获取 `reasoning_content` 和 `content`：

```python
stream = await self.client.chat.completions.create(
    model="deepseek-reasoner",
    messages=messages,
    stream=True,
)
reasoning_buf = ""
content_buf = ""
async for chunk in stream:
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        reasoning_buf += delta.reasoning_content
        await mq.publish("thinking_delta", agent_id, {"text": delta.reasoning_content})
    if delta.content:
        content_buf += delta.content
        await mq.publish("content_delta", agent_id, {"text": delta.content})
```

---

## 目录结构

```
multi_agent_react/
├── CLAUDE.md
├── requirements.txt
├── .env
├── main.py                    # FastAPI 启动入口
├── core/
│   ├── __init__.py
│   ├── agent.py               # 单 Agent ReAct 循环
│   ├── orchestrator.py        # 多 Agent 调度器
│   ├── context.py             # 上下文共享 + 摘要压缩
│   ├── message_queue.py       # 消息队列（asyncio.Queue）
│   ├── llm.py                 # DeepSeek 客户端封装 + 重试逻辑
│   └── tools/
│       ├── __init__.py
│       ├── base.py
│       ├── search.py
│       └── calculator.py
├── storage/
│   ├── __init__.py
│   └── db.py
├── logger/
│   ├── __init__.py
│   └── log.py
├── api/
│   ├── __init__.py
│   ├── routes.py
│   └── sse.py
└── frontend/
    └── index.html             # 含实时 Dashboard
```

---

## 模块详细规格

### 1. `core/llm.py` — DeepSeek 客户端封装

统一的 LLM 调用入口，所有 Agent 共用同一个实例：

```
类名：DeepSeekClient
初始化：
  - 从环境变量读取 DEEPSEEK_API_KEY
  - 初始化 openai.AsyncOpenAI(base_url="https://api.deepseek.com")
  - 内置指数退避重试（最多 3 次，初始 1s，系数 2）

数据类：
  TokenUsage(prompt_tokens, completion_tokens, total_tokens)
  LLMResponse(content, reasoning, usage: TokenUsage)

方法：
  async call(messages, model="deepseek-chat", tools=None, use_thinking=False) -> LLMResponse
  async call_stream(messages, model="deepseek-reasoner") -> AsyncGenerator[StreamChunk, None]
    StreamChunk(type: "thinking"|"content"|"done", text: str, usage: TokenUsage|None)

错误处理：
  - 429 Rate Limit：退避重试
  - 500/502：退避重试
  - 其他：记录日志后抛出，不重试
```

### 2. `core/agent.py` — ReAct 单 Agent

两种运行模式：

**模式 A：原生工具调用（推荐）**
使用 DeepSeek function calling，结构更可靠：

```
流程：
1. 将工具列表转换为 OpenAI tools 格式
2. 调用 deepseek-chat，传入 tools 参数
3. 若 response 包含 tool_calls，依次执行对应工具
4. 将 tool 结果以 role="tool" 追加，继续调用
5. 若 finish_reason == "stop"，提取最终答案
```

**模式 B：文本解析 ReAct（兜底）**
若工具调用失败，降级为文本解析模式，格式同原设计。

```
类名：ReactAgent
初始化参数：
  - agent_id: str
  - tools: list[BaseTool]
  - context: SharedContext
  - llm: DeepSeekClient
  - message_queue: MessageQueue
  - max_iterations: int = 10
  - use_thinking: bool = False  # 是否用 deepseek-reasoner

核心方法：
  async run(task: str) -> AgentResult
  
  每步执行后向 MessageQueue 发布事件，包含：
    - thinking（若 use_thinking=True，推送 reasoning_content）
    - action（工具名 + 参数）
    - observation（工具结果）
    - token_update（本步消耗的 token 数）

数据类：
  AgentResult(agent_id, task, final_answer, trajectory, total_tokens: TokenUsage)
```

### 3. `core/orchestrator.py` — 多 Agent 调度器

同原设计，新增：
- 调用 `llm.call()` 时使用 `model="deepseek-chat"`
- 任务拆分 prompt 要求模型返回纯 JSON，不加 markdown 代码块
- 收集每个 Agent 的 `AgentResult.total_tokens`，汇总后发布 `session_token_summary` 事件

### 4. `core/context.py` — 上下文共享与摘要压缩

调整阈值适配 DeepSeek 128k 窗口：

```python
MAX_CONTEXT_TOKENS = 128_000
COMPRESS_THRESHOLD = 0.70

async def maybe_compress(self, agent_id, llm: DeepSeekClient):
    tokens = sum(msg.get("_token_count", len(msg["content"]) // 4)
                 for msg in self.get(agent_id))
    if tokens / MAX_CONTEXT_TOKENS >= COMPRESS_THRESHOLD:
        # 用 deepseek-chat 做摘要（快速、省 token）
        summary = await llm.call(
            messages=[{
                "role": "user",
                "content": f"请将以下对话历史压缩为简洁摘要（不超过500字）：\n{self._format_history(agent_id)}"
            }],
            model="deepseek-chat"
        )
        self._replace_with_summary(agent_id, summary.content)
```

工具结果压缩（超过 20000 字符）：

```python
async def compress_tool_result(self, result: str, llm: DeepSeekClient) -> str:
    if len(result) <= TOOL_RESULT_MAX_CHARS:
        return result
    truncated = result[:TOOL_RESULT_MAX_CHARS]
    summary = await llm.call(
        messages=[{"role": "user", "content": f"摘要以下内容（100字以内）：\n{truncated}"}],
        model="deepseek-chat"
    )
    return f"[已压缩，原长{len(result)}字] {summary.content}"
```

### 5. `core/message_queue.py` — 消息队列

新增以下事件类型以支持 Dashboard：

```
事件类型：
  "agent_start"        - Agent 开始执行
  "thinking"           - deepseek-reasoner 的 reasoning_content 流
  "thinking_delta"     - 思考内容增量（流式）
  "content_delta"      - 回复内容增量（流式）
  "action"             - 工具调用（含工具名、参数）
  "observation"        - 工具返回结果
  "token_update"       - 单步 token 消耗 {agent_id, prompt, completion, cumulative}
  "context_compressed" - 触发了上下文压缩
  "agent_done"         - Agent 完成（含总 token 统计）
  "session_done"       - 所有 Agent 完成，含最终答案
  "error"              - 错误事件
```

### 6. `core/tools/base.py` — 工具基类

新增 `input_schema` 字段，支持 function calling：

```python
class BaseTool(ABC):
    name: str
    description: str
    input_schema: dict  # JSON Schema，用于 DeepSeek function calling
    
    @abstractmethod
    async def run(self, **kwargs) -> str: ...
    
    def to_openai_tool(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            }
        }
```

### 7. `storage/db.py` — SQLite 持久化

新增 token 统计表：

```sql
CREATE TABLE IF NOT EXISTS token_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    agent_id TEXT,
    step_index INTEGER,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

新增方法：
- `async save_token_usage(session_id, agent_id, step_index, usage: TokenUsage)`
- `async get_session_token_summary(session_id) -> dict`

### 8. `api/routes.py` + `api/sse.py` — FastAPI + SSE

路由同原设计，新增：

```
GET /tokens/{session_id}
  返回该会话各 Agent 的 token 明细和汇总

GET /thinking/{session_id}/{agent_id}
  返回该 Agent 所有步骤的 reasoning_content（若使用思考模式）
```

SSE 新增事件：

```
event: thinking
data: {"agent_id": "agent-0", "text": "让我思考一下这个问题..."}

event: token_update
data: {"agent_id": "agent-0", "prompt": 1240, "completion": 380, "cumulative": 4820}

event: context_compressed
data: {"agent_id": "agent-0", "before_tokens": 91000, "after_tokens": 3200}
```

---

## 前端 Dashboard 规格

`frontend/index.html` 单文件，实现以下可视化模块（纯原生 JS，无框架依赖）：

### 顶部指标卡（4 个）

| 指标 | 数据来源 |
|------|---------|
| 总 Token 消耗 | 累加所有 `token_update` 事件 |
| 活跃 Agent 数 | 统计状态为 running 的 Agent |
| 累计推理步骤 | 统计 action 事件总数 |
| 运行耗时 | 前端计时，从 `agent_start` 开始 |

### Agent 卡片（每个 Agent 一张）

- 状态徽章：idle / running / done
- 步骤列表：实时追加 Thought / Action / Observation，超过 6 条时折叠旧条目
- **Thinking 面板**（仅 deepseek-reasoner 触发）：灰色背景，展示 `reasoning_content` 流式文字
- 迭代进度条：当前轮次 / max_iterations

### Context Window 使用率

- 三条进度条，对应三个 Agent
- 基于 128k 上下文窗口
- 进度 ≥ 70% 时进度条变橙色，显示"压缩即将触发"提示
- 触发压缩后进度条重置并闪烁绿色

### 事件时间轴

- 横轴为绝对时间
- 不同 Agent 用颜色区分（紫 / 蓝 / 橙）
- 各步骤类型用形状区分：圆点=thought，三角=action，方块=observation

### Token 消耗折线图

- 横轴为步骤序号，纵轴为累计 token
- 三条线对应三个 Agent
- 使用原生 Canvas 绘制，不引入 Chart.js 等库

### 结构化事件 Log

- monospace 字体，带时间戳 + agent 标识 + 步骤类型
- 自动滚动到最新一条
- 颜色编码：思考=紫，工具调用=橙，观察=灰，完成=绿，错误=红

---

## 环境变量（`.env`）

```
DEEPSEEK_API_KEY=your_key_here
DEEPSEEK_BASE_URL=https://api.deepseek.com

# 模型配置
MODEL_CHAT=deepseek-chat          # 工具调用、任务拆分、结果合并
MODEL_REASONER=deepseek-reasoner  # 复杂推理（可选，token 消耗更多）
USE_THINKING_MODE=false           # 设为 true 启用 deepseek-reasoner

# 上下文管理（基于 128k 窗口）
MAX_CONTEXT_TOKENS=128000
CONTEXT_COMPRESS_THRESHOLD=0.7
TOOL_RESULT_MAX_CHARS=20000

# Agent 配置
MAX_AGENT_ITERATIONS=10

# 基础设施
DB_PATH=./data/sessions.db
LOG_PATH=./logs/app.log
```

---

## 依赖清单（`requirements.txt`）

```
openai>=1.30.0          # DeepSeek 兼容接口（非 anthropic SDK）
fastapi>=0.111.0
uvicorn[standard]>=0.29.0
aiosqlite>=0.20.0
loguru>=0.7.0
pydantic>=2.0.0
python-dotenv>=1.0.0
httpx>=0.27.0
```

---

## 构建顺序

严格按此顺序，每步完成后运行测试再继续：

1. **LLM 客户端**：`core/llm.py` — 先跑通 DeepSeek API 的普通调用和思考模式调用
2. **基础设施层**：`logger/` → `storage/` → `core/message_queue.py`
3. **工具层**：`core/tools/base.py`（含 `to_openai_tool()`）→ `calculator.py` → `search.py`
4. **上下文层**：`core/context.py`
5. **Agent 核心**：`core/agent.py`（先用 `deepseek-chat` + function calling 跑通单 Agent）
6. **调度层**：`core/orchestrator.py`
7. **API 层**：`main.py` → `api/routes.py` → `api/sse.py`
8. **前端 Dashboard**：`frontend/index.html`

---

## 测试要求

- `tests/test_llm.py`：验证 `deepseek-chat` 和 `deepseek-reasoner` 调用均能正确解析 token 用量和 reasoning_content
- `tests/test_tool_calling.py`：验证 function calling 模式下工具被正确解析和执行
- `tests/test_context.py`：模拟 token 超阈值，验证压缩逻辑
- `tests/test_agent.py`：单 Agent 完整 ReAct 循环
- `tests/test_orchestrator.py`：3 个 Agent 并行执行，验证结果合并
- `tests/test_sse.py`：验证 `token_update` 和 `thinking` 事件正确推送

---

## 注意事项

- **不使用 LangChain 或 anthropic SDK**，统一用 `openai.AsyncOpenAI` 接 DeepSeek
- `deepseek-reasoner` 的 `reasoning_content` 绝对不能出现在下一轮的 messages 中
- 思考模式不支持 `temperature`、`top_p` 等参数，调用时不要传这些字段
- Token 计数用 API 返回的精确值，不要自己估算
- 工具调用异常统一捕获后作为 observation 返回，不中断 Agent 循环
- 日志中不要打印 API Key
- SQLite 目录在首次启动时自动创建
