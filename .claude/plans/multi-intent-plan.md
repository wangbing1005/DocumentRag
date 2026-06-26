# 多步意图(multi)完整实现方案

## 目标
把 multi 意图做成真正的"会看情况拐弯的任务流":**状态机 + 动态分支 + 循环 + 异步长任务**。
终点动作到"列出清单"为止,导出 Excel 留占位接口(与"导出放后面"一致)。

以客户例子为基准:
> "统计近三年各部门借阅频次,若某部门>50次,则列出清单并生成Excel"

执行流:聚合统计 → 逐部门判断>50(循环+条件) → 满足的走"列清单"分支 → (导出占位) → 完成

---

## 一、现状与差距

现有 `_execute_workflow` 已有:状态顺序推进、状态状态(pending/completed/failed)、真聚合分组计数。
缺:
1. **动态分支**:现在是"按条件过滤数据",不是"按条件跳到不同动作"。
2. **循环**:对"各部门"逐个处理的能力没有。
3. **异步长任务**:整个流程同步跑,无任务ID/进度查询。

---

## 二、改动清单(5 块)

### 1. 模型层 `app/models.py`
- `ExecutionPlanWorkflowState` 增加字段:
  - `on_true: Optional[str]` / `on_false: Optional[str]` — 条件分支跳转目标 state_id
  - `loop_over: Optional[str]` — 循环对象来源变量(如分组结果)
  - `loop_item_action: Optional[str]` — 每次循环执行的动作
- 新增 `WorkflowTask` dataclass:`task_id / status(pending/running/completed/failed) / progress(当前state/总数) / result(FinalResult) / error / created_at`

### 2. 执行器 `app/agents/hybrid_retrieval.py` — 重写 `_execute_workflow`
改为"状态图驱动",不再单纯顺序循环:
- 维护 `current_state_id`,按 `on_true/on_false` 跳转,而非固定 for 顺序
- `action="condition_branch"`:算条件 → 真跳 on_true、假跳 on_false(真正的动态分支)
- `action="loop_retrieve"`:对 `loop_over` 的每个对象(如每个>50的部门)循环检索,汇总结果
- `action="list_export"`:产出清单(JSON);导出 Excel 占位(metadata 标 `export_pending=true`)
- 保留聚合 `aggregate_query`、状态状态跟踪、失败中断
- 防死循环:最大状态步数上限(如 20)

### 3. 计划生成 `app/agents/intent_router.py` — 改 `_plan_multi`
产出带分支跳转/循环的状态图:
- retrieve(检索) → aggregate(聚合) → condition_branch(判断有无>N的组)
  - on_true → loop_retrieve(逐个满足的组列清单) → list_export(清单+导出占位) → end
  - on_false → end(返回"无符合条件项")
- 从查询解析:聚合维度(`_infer_group_by`)、阈值条件(`_extract_condition`)、是否需要清单/导出

### 4. 任务管理器(新) `app/services/search/task_manager.py`
- 模块级单例 `TaskManager`:内存 dict 存 `task_id → WorkflowTask`
- `submit(query)`:建任务、起后台线程跑 `AdvancedRetrievalOrchestrator().run(query)`、返回 task_id
- `get(task_id)`:返回任务状态/进度/结果
- 线程安全(threading.Lock);进度由执行器通过回调更新
- 内存存储:进程重启丢失(本期够用,需要持久化再说)

### 5. API 层 `app/api/search.py` + `app/schemas/search.py`
**单接口自动转异步**(已定):
- `POST /api/search/advanced`:内部先做意图识别
  - 非 multi(simple/serial/parallel)→ 同步跑完返回结果(格式不变,兼容现有前端)
  - multi → 提交后台任务,**立即返回** `{async: true, task_id, status: "running"}`
- `GET /api/search/task/{task_id}`:轮询 → `{status, progress: {current_state, total}, result?, error?}`
- 前端逻辑:调 advanced,若响应含 `async: true` 则拿 task_id 轮询 task 接口;否则直接用结果
- schema 新增:`TaskStatusResponse`;响应仍走 success() 包装

> 注:意图识别要在进 orchestrator 前先跑一次(或 orchestrator.run 内部判断到 multi 时抛出"需异步"信号)。
> 采用:orchestrator 新增 `run_or_submit(query)`,内部识别 multi 则交 TaskManager 返回 task_id,否则同步 run。

---

## 三、设计选择(已定)

**异步触发方式 = 单接口自动转**:
`/search/advanced` 自动判断 multi → 转异步返回 task_id。前端统一一个提交接口,
返回含 `async: true` 时改走轮询。返回格式兼容:非 multi 时格式与现在完全一致。

---

## 四、验证
- 单测扩展 `tests/test_four_intents.py`:
  - 动态分支:condition 真→走 on_true,假→走 on_false
  - 循环:loop_retrieve 对多个对象各检索一次
  - 异步:submit 返回 task_id,轮询最终 completed 且结果正确
  - 防死循环:超过最大步数中断
- 跑全量 pytest 确认无回归(当前 119 passed)

---

## 五、不做(明确边界)
- ❌ 真生成 Excel 文件(留占位,终点到清单 JSON)
- ❌ 任务持久化(内存存储,进程重启丢失)
- ❌ 分布式任务队列(单进程线程池够用)
