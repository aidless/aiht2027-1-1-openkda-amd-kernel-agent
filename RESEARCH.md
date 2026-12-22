# 研究计划 · 课题 1.1 面向 AMD 的开源多后端 Kernel Design Agent（OpenKDA）

立项日期：2026-12-15。本文只分已验证和未验证两类，不把计划写成结论。

## 要回答的问题

- RQ1：算子生成与验证在 AMD 后端能不能达到与原后端可比的正确率？
- RQ2：Strix Halo、R9700 与 W7900 上单算子和 SGLang 端到端的加速比各是多少？
- RQ3：多后端抽象会不会让生成质量或调优空间明显变差？

## 已经验证的

- 官网课题信息：课题名、方向、Mentor 和摘要来自赛事主页 https://modelscope.cn/active/AIHT2027（2026-12-14 读取）。
- 本地管线：标准库环境探针和单元测试在本仓可跑，探针只报告缺件。
  本机具体缺哪些包、命令、数据和算力，以 `python3 src/env_probe.py --output results/env_probe.json` 的输出为准。

## 未验证的（不能引用为结论）

- 核心方法在本课题的真实数据、真实硬件和真实负载上是否成立：未知。
- 任何性能、准确率、收益数字：本仓目前没有实测数字，对外引用时不得编造。

第一步（先做什么）：

- 固定上游 KDA 版本并记录 commit，形成接口清单
- 先写算子正确性验证脚本的离线冒烟，不声称 AMD 性能
- 确认 AMD 算力后按同一基准跑单算子与端到端对照

## 数据需求

| 数据 | 用途 | 状态 |
| --- | --- | --- |
| 本地探针与配置 | 量清缺件，排开工顺序 | 已有（`src/env_probe.py`、`topic_config.json`） |
| 上游代码或公开数据 | 复现基线、做最小对照 | 待选型并固定版本，未确认前不写死名字之外的参数 |
| 赛事真实数据或算力环境 | 本课题要求的正式评测 | 待向 Mentor 确认获取方式 |

`topic_config.json` 里的 `required_paths` 是开工前要就位的本地路径，探针会逐项报缺。

## 算力需求

- AMD Strix Halo、R9700 或 W7900 算力（待向 Mentor 确认获取方式）
- 本机只有 NVIDIA 笔记本 GPU，不能代替 AMD 实测

原则：没有确认的算力不写死型号和额度；本机资源只够标准库探针和小规模冒烟时，文档会明说，不外推正式结论。

## 里程碑与截止（官网：报名截止 2027-01-10，最终提交 2027 年 3 月上旬）

1. 2026-12：立项仓 + 环境探针 + 研究计划（本仓当前状态）。
2. 2027-01：确认真实数据、算力和硬件获取途径；拿到后先复现基线并存原始数字。
3. 2027-02：完成核心原型最小闭环，同口径对照并记录失败案例。
4. 2027-03 上旬：交付可运行、可复现的开源件（代码、文档、测试、复现脚本、结果），同步发魔搭社区与 GitHub，课题交付形态以官网该题详情为准。

## 放弃条件（预先写死，避免沉没成本）

- 若真实数据或算力在报名窗口内拿不到：结论只能停在本地冒烟级别，明确标注不可外推，不冒充完成课题。
- 若最小闭环的对照数字不成立：保留证伪记录并转次优方案，不换评测口径凑正结论。
- 若某项前置依赖（上游、硬件、授权）确认不可得：及时与 Mentor 沟通降级范围并写进仓库，不静默拖延。

## 风险

- 课题真实数据、算力或硬件可能只在赛事环境内可得，本地节奏会被报名审核和资源排队卡住。
- 上游版本变化会导致基线漂移，开工后必须固定 commit 和环境并存原始输出。
- 本机同时跑多项重任务时墙钟会明显变长，跑数时选空闲时段并记录机器状态。

## 深入研究结论（2026-12-16 回写）

- 分档：A-部分（离线冒烟）/ 正式验证 C 档。
- 最小切口：固定 SGLang commit 的 kda_kernels 接口清单（算子名/签名/后端枚举）+ 3-5 个小算子参考实现，种子固定输入跑误差复算冒烟脚本并落盘；无独立 OpenKDA 仓，实为 SGLang 内 kda_kernels。
- 判据硬门：接口清单与上游实际导出符号逐项对齐（缺口列明）；冒烟脚本重复跑出同一误差记录（max abs diff、容差通过率）。本步不判 AMD 性能。
- 当前阻塞/下一步：AMD 算力（Strix Halo/R9700+ROCm）与确切仓/commit 待 Mentor 定版。
- 依据：本地五簇深挖档案 `aiht2027-research/dossiers/systems-hardware-cluster.md §2.1`（外部数字仅引用其中已核验标注者，未核实项不得引用）。本节是研究设计回写，不代表核心原型已完成。

## 本轮实测（2026-12-16 全做批次二）

- 上游取证（本机 curl 实测）：`sgl-project/sglang` main 的 `python/sglang/kernels/kda_kernels/README.md` 已取回并落盘快照 `data/upstream/kda_kernels_README.md`（2823 bytes，sha256 前16位 `d0ad3360c59e6a17`）；取证时 main HEAD=`ae320d33ece3…`（`git ls-remote` 实测）；来源/哈希登记在 `data/upstream/PROVENANCE.json`。GitHub contents 目录 API 当日返回 403（rate limit），jsDelivr 清单未含该路径——目录级清单如实记 unavailable，未编造文件名。
- 接口清单解析（`src/interface_inventory.py`）：原文实际登记后端枚举 CUDA/Triton/CuTe DSL/CUTLASS、GPU 目标 SM120/SM121/SM12x/gfx950、表格 10 行算子族、实现文件 16 个；README 无函数签名，签名线索记 None 待定版源码核对。本仓期望清单 13 条（来源逐条标注）与上游文本对齐覆盖 13/13；无上游文本时走降级路径（覆盖率 None，非 0）。
- 离线冒烟（`src/smoke_check.py`，不判 AMD 性能）：matmul/softmax/rmsnorm/layernorm 四算子固定种子 20261216 复算，max abs diff ∈ [0, 4.5e-16]，4/4 过 1e-9 容差；重复运行逐位一致（测试断言）。
- 测试：`python3 -m unittest discover -s tests -v` → Ran 8 tests OK（含原 env_probe 3 个 + 新增 5 个）；demo：`python3 scripts/run_demo.py` → `results/demo.json`。
- 未验证：无 AMD 硬件（Strix Halo/R9700+ROCm），上游正确率与 AMD 性能均未测；确切仓/commit 待 Mentor 定版后替换快照并重算覆盖。
