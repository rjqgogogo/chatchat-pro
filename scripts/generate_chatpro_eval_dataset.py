"""Generate the deterministic public ChatChat Pro Chinese QA v1 dataset."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT / "benchmarks" / "datasets"

TOPICS = [
    ("账号密码", "密码重置", "员工可在门户安全设置中重置密码，验证码有效期为十分钟。"),
    ("差旅报销", "报销时限", "差旅结束后十五个自然日内提交报销，发票需清晰完整。"),
    (
        "采购审批",
        "采购额度",
        "单笔采购超过五万元时需要部门负责人和财务负责人共同审批。",
    ),
    ("年假制度", "年假结转", "未休年假最多结转五天，结转假期须在次年三月底前使用。"),
    (
        "服务发布",
        "发布窗口",
        "生产发布窗口为每周二和周四二十点，紧急发布需值班经理批准。",
    ),
    (
        "数据备份",
        "备份保留",
        "业务数据库每日全量备份，备份文件保留三十天并每季度恢复演练。",
    ),
    ("故障响应", "响应等级", "一级故障五分钟内响应，二级故障十五分钟内响应。"),
    ("访问权限", "权限复核", "系统权限每季度复核一次，离职账号应在四小时内停用。"),
    (
        "合同归档",
        "合同期限",
        "已签署合同由法务归档，纸质原件和电子扫描件至少保存十年。",
    ),
    ("客户工单", "工单升级", "客户工单超过二十四小时未解决时自动升级给服务经理。"),
    ("资产领用", "资产登记", "领用电脑前需完成资产登记，归还时由管理员核验序列号。"),
    ("会议室", "会议取消", "会议开始前两小时可自行取消，逾期取消计入月度使用统计。"),
    ("代码评审", "合并要求", "主分支合并至少需要两名评审人通过且持续集成检查成功。"),
    ("漏洞管理", "修复期限", "高危漏洞七天内修复，中危漏洞三十天内修复。"),
    ("日志留存", "审计日志", "核心系统审计日志在线保留一百八十天，归档保留三年。"),
    ("供应商", "供应商复评", "关键供应商每年复评一次，评分低于七十分时暂停新增采购。"),
    ("培训考试", "考试补考", "入职培训考试低于八十分需在七个工作日内完成一次补考。"),
    (
        "远程办公",
        "远程申请",
        "远程办公需提前一个工作日申请并通过企业 VPN 访问内部系统。",
    ),
    ("证书管理", "证书续期", "公网证书到期前三十天触发续期任务，到期前七天再次告警。"),
    (
        "容量管理",
        "容量阈值",
        "磁盘使用率达到百分之八十时告警，达到百分之九十时禁止扩容外操作。",
    ),
    ("发布回滚", "回滚条件", "发布后错误率连续五分钟超过百分之一时执行自动回滚。"),
    ("隐私请求", "删除请求", "用户数据删除请求需在三十日内完成并保留处理记录。"),
    ("发票管理", "发票验真", "金额超过一千元的增值税发票必须通过税务平台验真。"),
    ("招聘面试", "面试反馈", "面试官应在面试结束后二十四小时内提交结构化反馈。"),
    ("机房访问", "访客陪同", "外部访客进入机房需安全负责人批准并由内部员工全程陪同。"),
    (
        "密钥轮换",
        "轮换周期",
        "生产环境访问密钥每九十天轮换一次，旧密钥保留七天过渡期。",
    ),
    ("知识库", "文档复审", "知识库文档每半年复审一次，过期内容由负责人标记并下线。"),
]

UNANSWERABLE = [
    "量子计算机的室温纠错流程是什么？",
    "火星基地的氧气配给标准是多少？",
    "深海采矿机器人如何申请维修？",
    "卫星发射窗口由哪个部门批准？",
    "公司是否提供时间旅行设备？",
    "月球会议室的预订规则是什么？",
    "反物质仓库的访问权限如何复核？",
    "星际客户工单多久自动升级？",
    "恐龙化石采购需要几名负责人审批？",
    "海底城市的远程办公网络是什么？",
    "太阳能飞船证书何时续期？",
    "虚拟火山的容量阈值是多少？",
]


def write_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items),
        encoding="utf-8",
    )


def main() -> None:
    corpus: list[dict] = []
    questions: list[dict] = []
    templates = [
        "{title}中的{key}具体规定是什么？",
        "请说明{key}的时间或数量要求。",
        "员工处理{title}事项时应遵守什么规则？",
        "根据制度，{key}需要满足哪些条件？",
    ]
    for index, (title, key, fact) in enumerate(TOPICS, start=1):
        document_id = f"doc_{index:03d}"
        chunk_id = f"chunk_{index:03d}"
        citation_id = f"{document_id}:p1:{chunk_id}"
        corpus.append(
            {
                "document_id": document_id,
                "chunk_id": chunk_id,
                "citation_id": citation_id,
                "title": title,
                "text": f"{title}制度。{key}：{fact}",
                "source": f"demo/{title}.md",
                "page": 1,
            }
        )
        for template_index, template in enumerate(templates, start=1):
            questions.append(
                {
                    "id": f"qa_{index:03d}_{template_index}",
                    "question": template.format(title=title, key=key),
                    "answer": fact,
                    "answerable": True,
                    "expected_chunk_ids": [chunk_id],
                    "expected_document_ids": [document_id],
                    "expected_citation_ids": [citation_id],
                    "category": title,
                }
            )
    for index, question in enumerate(UNANSWERABLE, start=1):
        questions.append(
            {
                "id": f"qa_unanswerable_{index:03d}",
                "question": question,
                "answer": "当前知识库证据不足，暂不作答。",
                "answerable": False,
                "expected_chunk_ids": [],
                "expected_document_ids": [],
                "expected_citation_ids": [],
                "category": "拒答",
            }
        )
    if len(questions) != 120:
        raise RuntimeError(f"Expected 120 examples, got {len(questions)}")
    write_jsonl(DATASET_DIR / "corpus_v1.jsonl", corpus)
    write_jsonl(DATASET_DIR / "qa_v1.jsonl", questions)


if __name__ == "__main__":
    main()
