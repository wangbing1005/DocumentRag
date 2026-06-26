# DocumentRag — 档案智能检索(RAG)与编研系统

基于 **seekdb**(OceanBase AI-Native 搜索数据库)的档案 RAG 系统:把公文档案
灌入本地知识库,用自然语言提问,经"多路检索 + 重排 + 大模型"产出**带出处的
问答答案**或**成体系的编研报告**。所有能力以**开放 HTTP API** 交付。

> 详细需求与技术方案见 [`需求文档.md`](./需求文档.md)。

## 能力一览
- **智能问答(QA)**:自然语言提问 → 检索档案证据 → 大模型作答,**标注档案出处、不杜撰**。
- **编研写作**:三角色(历史/分析/档案员)协同讨论 → 动态大纲 → 分章成文。
- **多路混合检索**:关键词 + 全文(IK 中文分词)+ 向量(HNSW)三路召回后重排。

## 架构

```
档案 jsonl ──(导入)──> seekdb(向量+IK全文) <──检索── 检索器
                                                        │
   用户 ── HTTP API ── Query理解 ── 多路检索 ── 重排 ── Reader(LLM) ── Answer
                                                        ├── 问答(带出处)
                                                        └── 编研(大纲+报告)
```

| 模块 | 职责 |
|------|------|
| `run.py` | 服务入口(uvicorn 启动) |
| `app/config/` | 全量环境变量加载与校验 |
| `app/models.py` | 核心数据结构(ArchiveDocument 等) |
| `app/constants.py` | 枚举/常量(字段白名单、停用词、响应码等) |
| `app/db.py` | seekdb 连接(pymysql)与健康检查 |
| `app/llm/` | Embedding + Chat 大模型封装(懒加载) |
| `app/services/` | 业务层:ingest / retriever / qa / editorial |
| `app/schemas/` | pydantic 出入参 + 统一响应模型 |
| `app/core/` | 应用装配(create_app)、全局异常、鉴权 |
| `app/api/` | 路由层(每资源一个 router)|
| `app/lib/` | 通用工具(统一响应 helper、日志)|
| `tests/` | pytest 单元测试(47 项,覆盖纯逻辑与 API) |

## 技术栈
Python · FastAPI · **seekdb**(MySQL 协议,向量+全文一体) · 本地 Qwen3-8B-Chat ·
Embedding `bge-large-zh-v1.5`(1024 维,默认,可换)

## 前置条件
- Python 3.10+
- seekdb 已安装并可连接(MySQL 协议,默认端口 2881)
- 本地 LLM 与 Embedding 模型权重(路径经环境变量注入)
- GPU 可选(无 GPU 时 `LLM_DEVICE=cpu`,速度较慢)

## 配置(全部走环境变量)

复制 `.env.example` 为 `.env` 并填写(`.env` 不提交到仓库):

| 变量 | 说明 | 默认 |
|------|------|------|
| `SEEKDB_HOST` | seekdb 地址 | `127.0.0.1` |
| `SEEKDB_PORT` | 端口 | `2881` |
| `SEEKDB_USER` | 账号 | `root` |
| `SEEKDB_PASSWORD` | 密码 | (必填) |
| `SEEKDB_DATABASE` | 库名 | `documentrag` |
| `SEEKDB_TABLE` | 档案表名 | `ywb` |
| `EMBEDDING_MODEL_PATH` | 向量模型路径 | (必填) |
| `EMBEDDING_DIM` | 向量维度 | `1024` |
| `LLM_MODEL_PATH` | 生成模型路径 | (必填) |
| `LLM_DEVICE` | 推理设备 | `cuda` |
| `RETRIEVE_TOP_K` | 默认返回条数 | `5` |
| `API_HOST` / `API_PORT` | API 监听 | `0.0.0.0` / `8000` |
| `API_KEY` | 接口鉴权令牌 | (必填) |
| `LOG_LEVEL` | 日志级别 | `INFO` |

## 快速开始

```bash
# 1. 安装依赖(Windows 用 py 启动器)
py -m pip install -r requirements.txt

# 2. 配置环境变量
copy .env.example .env   # 然后编辑 .env 填入连接信息与模型路径

# 3. 建表(DDL 见下方"建表 DDL",在 seekdb 客户端手动执行,代码不建表)

# 4. 导入测试数据(jsonl → seekdb)
py -m app.services.ingest --path data

# 5. 启动 API 服务
py run.py
# 或工厂模式:
# py -m uvicorn app.core.app_factory:create_app --factory --host 0.0.0.0 --port 8000
# 打开 http://localhost:8000/docs 查看接口文档
```

## 建表 DDL

测试用最小表(以 `ywb` 表为蓝本裁剪),在 seekdb
客户端手动执行。表名需与环境变量 `SEEKDB_TABLE` 一致:

```sql
CREATE TABLE ywb (
    wjjdh    VARCHAR(200) PRIMARY KEY,   -- 档号
    ztm      VARCHAR(500),               -- 题名
    content  TEXT,                       -- 正文(展示用)
    raw_text TEXT,                       -- 全文索引列
    cwsj     VARCHAR(50),                -- 成文时间
    zrz      VARCHAR(200),               -- 责任者
    wh       VARCHAR(100),               -- 文号
    rm       VARCHAR(100),               -- 人名
    vector   VECTOR(1024),               -- 正文向量
    VECTOR INDEX idx_vec(vector) WITH (distance=l2, type=hnsw, lib=vsag),
    FULLTEXT INDEX ft_raw(raw_text) WITH PARSER ik PARSER_PROPERTIES = (ik_mode = "max_word")
);
```

> 完整字段版本见 `docs/schema.sql`(含 `ywb_full` 全字段表)。向量/全文索引语法以实际 seekdb 版本为准,
> 若执行报错按官方语法微调(检索 SQL 集中在 `app/services/retriever.py` 的 `_sql_*`)。

## API 用法

> 除 `/health` 外均需请求头 `Authorization: Bearer <API_KEY>`。

```bash
# 健康检查
curl http://localhost:8000/health

# 智能问答
curl -X POST http://localhost:8000/api/qa \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query":"扈万泰被聘为什么职务?","top_k":5}'

# 纯检索
curl -X POST http://localhost:8000/api/retrieve \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"query":"聘任 参事","max_results":10}'

# 生成编研大纲
curl -X POST http://localhost:8000/api/editorial/outline \
  -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" \
  -d '{"topic":"2026年重庆市政府人事任免情况分析"}'
```

| 方法/路径 | 说明 |
|-----------|------|
| `GET /health` | 健康检查(含 seekdb 连通性) |
| `POST /api/qa` | 智能问答(答案 + 出处) |
| `POST /api/retrieve` | 纯检索(返回档案四字段) |
| `POST /api/editorial/outline` | 生成编研大纲 |
| `POST /api/editorial/report` | 按大纲生成报告 |
| `POST /api/ingest` | 触发数据导入(管理) |

完整请求/响应示例见 [`需求文档.md` §7](./需求文档.md)。

## 数据说明
- 测试数据:`data/任职任免{,1}/*.jsonl`,公文,UTF-8,每行一条记录。
- 关键字段:`wjjdh`(档号)、`ztma`(题名)、`content`(正文)、`cwsja`(时间)、
  `zrza`(责任者)、`rm`(人名)等。导入时映射为 seekdb 表字段
  (`ztma→ztm`、`cwsja→cwsj`、`content→content/raw_text`)。

## 安全
- 所有接口经 `API_KEY` 鉴权;DB/LLM 端口不对外裸暴露。
- 配置全走环境变量,仓库不含明文密钥;`.env` 不提交。
- 用户输入进入 SQL 前参数化处理,防注入。

## 开发约定
见 [`CLAUDE.md`](./CLAUDE.md):先方案后编码;数据库只给 DDL 不代执行;
不擅自提交代码;中文沟通。

## 测试

```bash
py -m pytest tests/ -q
```
纯逻辑(配置校验、字段映射、SQL 构建、检索合并/重排、关键词回退、提示词、
API 鉴权与路由)均有单元测试覆盖,不依赖 seekdb 与 GPU 模型。

## 状态
✅ 核心代码已实现并通过 47 项单元测试(config / ingest / retriever / qa /
editorial / api)。

⏳ 待真实环境联调:
- seekdb 建表后,核对 `retriever.py` 中向量/全文 SQL 方言(`_sql_vector` /
  `_sql_fulltext`)与实际版本一致。
- 安装 GPU 模型依赖(torch/transformers/sentence-transformers),配置
  `EMBEDDING_MODEL_PATH`、`LLM_MODEL_PATH` 后跑通端到端导入与问答。
