"""验证 service 层 AgentScope 迁移:聚类与维度过滤场景。

测 rerank_group 的聚类(多次 generate,不同 temperature) + depth_exhaust 的维度过滤。
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from app.services.search.rerank_group import RerankGroupService
from app.services.search.depth_exhaust import DepthExhaustService
from app.models import ArchiveDocument, Dimension

# 构造测试档案:两类档案混合(任免类+技术类)
docs = [
    ArchiveDocument(doc_id=f"A{i}", title=f"扈万泰任免通知{i}", content="关于扈万泰任命为参事的决定"*20, date=f"202{i}", metadata={}, score=0.9)
    for i in range(15)
] + [
    ArchiveDocument(doc_id=f"B{i}", title=f"技术文档{i}", content="React组件设计指南与最佳实践"*20, date=f"202{i}", metadata={}, score=0.7)
    for i in range(15)
]

print("=== 1. 聚类发现维度(RerankGroupService) ===")
rgs = RerankGroupService()
dims = rgs._cluster_first_batch("扈万泰相关信息", docs[:100])  # 内部调 llm_client.generate
print(f"发现 {len(dims)} 个维度:")
for d in dims[:3]:
    print(f"  - {d['dimension_id']}: {d['dimension_name']} (target={d.get('is_target',False)})")

print("\n=== 2. 维度过滤(DepthExhaustService) ===")
des = DepthExhaustService()
# 构造人事维度
dim = Dimension(
    dimension_id="HR",
    dimension_name="人事任免",
    description="人员任免调动相关档案",
    is_target=True,
    seed_docs=docs[:3],
)
filtered = des._filter_by_dimension(dim, docs[10:20], docs[:3])  # 内部调 llm_client.generate
print(f"候选 {10} 条 → LLM 过滤后 {len(filtered)} 条")
print("过滤后档案ID:", [d.doc_id for d in filtered][:5])

print("\n=== 完成: 无 'Event loop is closed' 告警则成功 ===")
