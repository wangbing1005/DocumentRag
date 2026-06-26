## AgentScope 迁移完整复盘

执行日期: 2026-06
任务来源: CLAUDE.md 要求技术栈是 AgentScope 2.0,但原代码全是伪 Agent

---

### 一、迁移决策与范围界定

#### 1.1 agents 层(4 个文件,2 迁 2 不迁)

| 文件 | 决策 | 理由 |
|---|---|---|
| `intent_router.py` | ✅ **迁移**(Agent 层) | 主逻辑就是 LLM chat,典型的"智能体"任务 |
| `rerank.py` | ✅ **迁移**(Agent 层) | `llm_based` 分支调 chat 打分,`feature_fusion` 不动 |
| `query_preprocess.py` | ❌ **不迁** | 只有 embedding 向量化,无 chat 调用 |
| `hybrid_retrieval.py` | ❌ **不迁** | 纯 SQL 检索 + 工作流状态机,完全无 AI 调用 |

**判断标准**: 真正调 **LLM chat** 的才迁,embedding/检索逻辑不套 Agent 框架(避免死继承)。

#### 1.2 service 层(4 处,全迁移 Model 层)

| 文件 | 场景 | temperature | 决策 |
|---|---|---|---|
| `drift_orchestrator.py` | 维度总结 + 答案合并 | 0.3(稍发散) | ✅ **迁移**(Model 层) |
| `rerank_group.py` | 聚类发现维度 + 批次归类 | 0.1(求确定) | ✅ **迁移**(Model 层) |
| `depth_exhaust.py` | LLM 维度过滤 | 0.1(求确定) | ✅ **迁移**(Model 层) |
| `depth.py` | 线索抽取(人名/机构/事件) | 0.2 | ✅ **迁移**(Model 层) |

**为何不继承 Agent 基类?** service 的本质是"工具化的文本生成",每个方法用不同 prompt 和 temperature,
无固定 system_prompt、无工具、无 ReAct loop。正确映射是 **Model 层**,不是 Agent 层。

#### 1.3 legacy 保留(不影响生产)

- `app/services/search/intent.py` 的 `recognize_intent()` 函数 —— 旧意图识别逻辑,仅供 `tests/test_intent.py` 单元测试用,生产路径已切到 `IntentRouterAgent.route()`

---

### 二、核心技术方案

#### 2.1 Agent 层迁移(`intent_router` / `rerank`)

**基类 `BaseAgentScopeAgent`**(app/agents/base.py):
```python
class BaseAgentScopeAgent:
    agent_name: str       # 子类配置
    system_prompt: str    # 子类配置
    max_iters: int = 1    # 子类配置
    
    @property
    def agentscope_agent(self):
        # 懒加载 Agent(DeepSeekChatModel + credential + ReActConfig)
    
    async def _chat_text_async(self, user_content, max_retries=3) -> str:
        # 调用 agent.reply() + 指数退避重试(1s/2s/4s)
    
    async def _chat_json_async(self, user_content, max_retries=3) -> dict:
        # = _chat_text_async + _parse_json
```

子类只需:
```python
class IntentRouterAgent(BaseAgentScopeAgent):
    agent_name = "IntentRouter"
    system_prompt = INTENT_ROUTER_PROMPT
    max_iters = 1
```

#### 2.2 Model 层迁移(service 层 4 处)

**薄封装 `AgentScopeChatClient`**(app/llm/agentscope_chat.py):
- 与 `LLMClient` **同签名** `generate(prompt, max_tokens, temperature, ...)`
- 底层用 `DeepSeekChatModel`(__call__ 按调用传参)
- 业务代码零改动,只换 import 和实例化

**常驻事件循环桥接 `_LoopBridge`**(关键技术):
- service 在一次请求里多次调 `generate()`(drift 每维度、聚类每批),
  若反复 `asyncio.run()` → httpx AsyncClient 绑旧循环 → "Event loop is closed"
- 解法:进程级常驻后台循环 run_forever,所有异步调用通过 `run_coroutine_threadsafe` 提交,
  天然跨线程安全(适配 Starlette 线程池跨线程迭代 SSE 生成器)

```python
class _LoopBridge:
    _loop: Optional[asyncio.AbstractEventLoop] = None
    _lock = threading.Lock()
    
    @classmethod
    def run(cls, coro):
        if cls._loop is None:
            with cls._lock:
                if cls._loop is None:
                    loop = asyncio.new_event_loop()
                    threading.Thread(target=loop.run_forever, daemon=True).start()
                    cls._loop = loop
        return asyncio.run_coroutine_threadsafe(coro, cls._loop).result()
```

---

### 三、实施细节

#### 3.1 改动文件清单

**新增**:
- `app/agents/base.py` —— Agent 基类(agentscope_agent 懒加载 + 重试逻辑)
- `app/llm/agentscope_chat.py` —— Model 层薄封装 + 常驻循环桥接

**修改 - agents 层**:
- `app/agents/intent_router.py` —— 继承基类,删旧代码(model 初始化/重试循环/_parse_json),清理 json/time 导入
- `app/agents/rerank.py` —— 继承基类,`_llm_based_rerank` 改用基类 + 每条打分前清空 context(无状态隔离)

**修改 - service 层**(每处 3 行:import + 类型注解 + 懒加载实例化):
- `app/services/search/drift_orchestrator.py`
- `app/services/search/rerank_group.py`
- `app/services/search/depth_exhaust.py`
- `app/services/search/depth.py`

**修改 - 导出**:
- `app/llm/__init__.py` —— 加 `from .agentscope_chat import AgentScopeChatClient`

#### 3.2 rerank 的状态隔离坑(P0,已解决)

**问题**: AgentScope `agent.reply()` 会把每轮对话累积进 `state.context`(list),
下一轮自动带上全部历史。rerank 循环里逐条给 ≤20 条文档打分,如果不处理,
前一条会污染后一条。

**解法**: 每条打分前 `agent.state.context.clear()`,保证无状态独立评分。

---

### 四、验证覆盖

#### 4.1 测试套件
- **90 passed**(1.87s ~ 1.94s,零新失败,仅 jieba deprecation 告警)
- 覆盖:agents 层接口、service 层各模块单元

#### 4.2 端到端验证

**Agent 层**:
| 场景 | 输入 | 预期 | 结果 |
|---|---|---|---|
| 意图识别 simple | "查扈万泰" | intent=simple conf=0.95 | ✅ 通过 |
| 意图识别 parallel | "查扈万泰和蔡刚" | intent=parallel branches=2 | ✅ 通过 |
| rerank feature_fusion | 2 档案 | 按特征排序(0.75/0.378) | ✅ 通过 |
| rerank llm_based | 2 档案 | LLM 打分(相关0.85/无关0.24) | ✅ 通过 |

**service 层**(验证常驻循环桥接 + 无 "Event loop is closed" 告警):
| 场景 | 验证内容 | 结果 |
|---|---|---|
| drift 流式总结 | 2 维度各 5 档案 → 总结+溯源,多次调用 | ✅ 无告警,总结正常 |
| 聚类 | 30 档案(任免+技术混合)→ 发现 2 维度 | ✅ 无告警,判断准确(任免 target=true) |
| 维度过滤 | 10 候选档案 → LLM 过滤 | ✅ 无告警,过滤出 5 任免类 |
| 线索抽取 | 2 档案 → 抽人名/机构/事件 | ✅ 无告警,抽 7 线索(2 人/2 事件/3 机构) |

#### 4.3 生产链路追踪

```
POST /api/search/drift
  ├─ QueryPreprocessAgent.process()       [不迁:embedding]
  ├─ IntentRouterAgent.route()            [✅ Agent 层]
  └─ IntentOrchestrator.orchestrate()
       └─ UnifiedSearchEngine.search()
            ├─ BroadRecallService.recall()      [检索召回,无 AI]
            ├─ RerankGroupService.cluster()     [✅ Model 层:聚类]
            └─ DriftOrchestratorService.drift()  [✅ Model 层:总结]
                 └─ DepthExhaustService.exhaust() [✅ Model 层:过滤]
                      └─ DepthSearcher.search()    [✅ Model 层:线索抽取]
```

**确认**:生产入口 `app/api/search.py:80-81` 调的是 `IntentRouterAgent().route()`,
所有下游 LLM 调用均经过 AgentScope(Agent 层或 Model 层)。

---

### 五、遗留检查与结论

#### 5.1 全局搜索确认

✅ `LLMClient` 引用:仅剩 `app/llm/chat.py`(旧客户端保留)、`tests/test_llm.py`(单测)、
   `intent.py` 的 `recognize_intent()`(legacy 接口,仅测试用)

✅ 直接调 `/chat/completions` 或 `openai.*`: **零匹配**

✅ 生产路径 LLM 调用:已全部经过 AgentScope(Agent 层 2 处 + Model 层 4 处)

#### 5.2 最终状态

| 层 | 组件 | 技术栈 |
|---|---|---|
| **agents 层** | IntentRouterAgent<br>RerankAgent(llm_based) | AgentScope **Agent 层**<br>+ BaseAgentScopeAgent 基类<br>+ 懒加载 + 重试 + JSON 解析 |
| **service 层** | drift 总结/合并<br>聚类/归类<br>维度过滤<br>线索抽取 | AgentScope **Model 层**<br>+ AgentScopeChatClient 同签名封装<br>+ 常驻循环桥接(跨线程安全) |
| **检索/向量** | query_preprocess(embedding)<br>hybrid_retrieval(SQL/RRF) | 保持现状,不迁<br>(不涉及 chat,硬套是死继承) |

#### 5.3 结论

✅ **全量 AgentScope 迁移已收口完成**

- **agents 层**(2/4 迁移)符合设计原则:真正的"智能体"任务走 Agent 层,embedding/检索不套框架
- **service 层**(4/4 迁移)架构正确:Model 层薄封装保持 service 的工具化本质,不被扭成 Agent
- **生产链路**:所有 LLM 调用统一到 AgentScope 2.0,技术栈一致
- **测试覆盖**:单元测试(90 passed)+ 端到端验证(drift/聚类/过滤/线索)全通过
- **无遗留问题**:Event loop is closed 告警已消除,状态隔离已处理,无性能/正确性回归

---

### 六、关键技术要点记录

1. **Agent 层 vs Model 层的正确划分** —— 避免为了"统一"而留死继承
2. **常驻事件循环桥接** —— service 多次调用 + SSE 跨线程的唯一正确解
3. **状态隔离** —— rerank 逐条打分前清空 context,保证无状态
4. **同签名封装** —— 业务代码零改动,只换底层实现,降低风险
5. **按调用传参** —— DeepSeekChatModel 支持 per-call 传 temperature/max_tokens,
   service 每处参数不同(聚类 0.1 / 总结 0.3)靠这个实现

---

**签名**: AI Assistant  
**审核**: 待用户确认
