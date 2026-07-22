# ChatChat Pro

面向企业知识库场景的中文 RAG 系统，基于
[`chatchat-space/Langchain-Chatchat`](https://github.com/chatchat-space/Langchain-Chatchat)
进行源码级二次开发。项目覆盖复杂文档解析、增量索引、混合检索与重排、证据约束生成、
多租户权限隔离、离线评测和性能观测。

本仓库保留上游完整历史与 Apache-2.0 许可证。新增核心代码集中在
[`libs/chatchat-server/chatchat_pro`](libs/chatchat-server/chatchat_pro)。

## 核心能力

- PDF、Markdown、TXT、DOCX 统一解析，支持 MinerU/OCR 适配与结构感知分块。
- 文档和 Chunk 指纹、增量 create/update/delete、事务回滚及 Embedding 缓存。
- BM25、向量检索、Multi-Query、HyDE、RRF 融合及跨编码器重排。
- 基于证据充分度的回答与拒答、引用白名单校验和结构化 SSE 输出。
- Tenant、Knowledge Base、RBAC 权限隔离及审计日志。
- 固定数据集、检索消融、生成质量、延迟和并发负载评测。

## 系统架构

```mermaid
flowchart LR
  A["PDF / Office / Markdown / TXT"] --> B["解析与规范化"]
  B --> C["结构感知分块"]
  C --> D["增量索引"]
  D --> E["BM25 + Vector"]
  E --> F["RRF Fusion"]
  F --> G["Reranker"]
  G --> H["Evidence Gate"]
  H --> I["LLM Generation"]
  I --> J["Citations + SSE"]
```

## 实测结果

AutoDL GPU 固定 Held-out 检索集：

| 指标 | Hybrid RRF 基线 | 优化后 |
| --- | ---: | ---: |
| Hit@5 | 0.3974 | 0.9103 |
| Recall@5 | 0.3526 | 0.8269 |
| MRR | 0.2438 | 0.7701 |
| nDCG@5 | 0.2625 | 0.7468 |

全量 150 题真实 SSE 生成评测：

- 回答率：`0.9385`
- 拒答准确率：`1.0000`
- Citation precision / recall：`0.6699 / 0.6769`
- 端到端延迟 p95：`5.532s`
- ChatChat Pro 测试：`134 passed`
- 全 server 测试：`143 passed`

检索、生成和延迟采用独立口径，完整方法与边界见
[检索优化](docs/chatchat_pro/RETRIEVAL_OPTIMIZATION.md)、
[生成质量](docs/chatchat_pro/GENERATION_QUALITY_M8_2.md)和
[测试说明](docs/chatchat_pro/TESTING.md)。

## 快速启动

Windows 本机配置保存在被 Git 忽略的 `.env.chatpro`，可从
`.env.chatpro.example` 创建：

```powershell
.\scripts\init_chatpro_local.ps1
.\scripts\start_chatpro_local.ps1

# 新终端执行健康检查和演示
.\scripts\check_chatpro_health.ps1
.\scripts\demo_chatpro_local.ps1
```

启动后的本地入口：

- Swagger：`http://127.0.0.1:7861/docs`
- ChatChat Pro UI：`http://127.0.0.1:7861/chatpro`

这些地址仅在本机服务启动后访问，GitHub 仓库本身不托管在线服务。

![ChatChat Pro local Swagger](docs/chatchat_pro/images/local_swagger.png)

## 测试与评测

```powershell
.\.venv\Scripts\python.exe -m pytest libs/chatchat-server/tests/chatchat_pro -q
.\.venv\Scripts\python.exe -m ruff check libs/chatchat-server/chatchat_pro libs/chatchat-server/tests/chatchat_pro
.\scripts\run_chatpro_benchmark_v2.ps1 -TopK 5 -CandidateLimit 30
.\scripts\run_chatpro_generation_benchmark.ps1 -PerCategory 2
```

## 工程文档

- [系统架构](docs/chatchat_pro/ARCHITECTURE.md)
- [API 示例](docs/chatchat_pro/API_EXAMPLES.md)
- [安全设计](docs/chatchat_pro/SECURITY.md)
- [性能说明](docs/chatchat_pro/PERFORMANCE.md)
- [消融结果](docs/chatchat_pro/ABLATION_RESULTS.md)
- [AutoDL GPU 环境](docs/chatchat_pro/AUTODL_GPU_SETUP.md)
- [最终验收](docs/chatchat_pro/VERIFICATION.md)

## 项目边界

- 指标来自固定本地或 AutoDL 实验环境，不代表公网生产 SLA。
- 模型、数据库、索引、运行日志和真实密钥均未提交到仓库。
- 当前仓库展示可复现的本地服务与 GPU 评测，公网域名、TLS 和长期托管属于独立部署工作。

## 上游与许可证

- Upstream：[`chatchat-space/Langchain-Chatchat`](https://github.com/chatchat-space/Langchain-Chatchat)
- License：[Apache License 2.0](LICENSE)
