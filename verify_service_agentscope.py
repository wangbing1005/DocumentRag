"""验证 service 层 AgentScope 迁移:drift 流式总结场景。

测真实路径:drift() yield 多维度 → 每维度调 generate 总结+合并 → 常驻循环桥接生效。
成功标志:产出 drift batch、无"Event loop is closed"告警。
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from app.services.search.drift_orchestrator import DriftOrchestratorService
from app.models import Dimension, ArchiveDocument

# 构造测试维度:两个维度,每维度5条档案
dims = [
    Dimension(
        dimension_id="A",
        dimension_name="任免情况",
        description="扈万泰的任免调动记录",
        is_target=True,
        seed_docs=[
            ArchiveDocument(doc_id=f"doc{i}", title=f"扈万泰{['任职','调动','聘任','免职','任命'][i%5]}通知",
                           content=f"重庆市政府关于扈万泰{['任职','调动','聘任','免职','任命'][i%5]}的决定,详细内容略"*20,
                           date=f"202{i}", metadata={}, score=0.9)
            for i in range(5)
        ],
    ),
    Dimension(
        dimension_id="B",
        dimension_name="履历背景",
        description="扈万泰的教育与工作经历",
        is_target=True,
        seed_docs=[
            ArchiveDocument(doc_id=f"bio{i}", title=f"扈万泰{['简历','学历','经历','背景','履历'][i%5]}材料",
                           content=f"扈万泰,男,汉族,生于某年,毕业于某大学某专业,历任某某职务等等"*20,
                           date=f"201{i}", metadata={}, score=0.85)
            for i in range(5)
        ],
    ),
]

orchestrator = DriftOrchestratorService()

print("=== 开始 drift 流式生成 ===")
batch_count = 0
for batch in orchestrator.drift(dims, "帮我查扈万泰的信息"):
    batch_count += 1
    print(f"\n[Batch {batch.batch_id}] 维度: {batch.dimension_name}")
    print(f"  文档数: {batch.document_count}")
    print(f"  问题: {batch.question[:80]}...")
    print(f"  答案: {batch.answer[:120]}...")
    print(f"  溯源数: {len(batch.sources)}")

print(f"\n=== drift 完成: {batch_count} 批次 ===")
print("=== 无 'Event loop is closed' 告警则成功 ===")
