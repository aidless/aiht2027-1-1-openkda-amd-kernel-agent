# AIHT2027 课题 1.1 · 面向 AMD 的开源多后端 Kernel Design Agent（OpenKDA）

魔搭 AI 公开赛 2027（AI Hackathon Tour 2027）参赛仓库，官网：https://modelscope.cn/active/AIHT2027

- 方向：方向一 · Infra 系统与异构算力
- 课题代码：1.1
- Mentor：Kevin Mi（RadixArk MTS，SGLang Maintainer）、Yichi Zhang（RadixArk MTS，SGLang Maintainer）

## 当前状态（2026-12-15 立项）

- [x] 本仓已按课题建立，官网课题信息已核对（见文末来源）。
- [x] 本地标准库环境探针和单元测试可跑，只报告缺件，不冒充完成。
- [ ] 核心原型、真实数据、真实硬件验证均未开始，具体阻塞见下方和 `RESEARCH.md`。

## 快速开始

只依赖 Python 标准库，不需要虚拟环境。先跑探针看本机缺什么：

```bash
# 单元测试（预期输出: Ran 3 tests ... OK）
python3 -m unittest discover -s tests -v

# 环境探针：逐项报告包、命令、数据路径和 GPU 工具的缺件情况
python3 src/env_probe.py

# 把探针报告存盘
python3 src/env_probe.py --output results/env_probe.json
```

## 课题要点（官网摘要）

把 KDA 的算子生成、验证与调优迁移到 AMD，在 Strix Halo 上测量算子和 SGLang 端到端加速，进阶验证使用 R9700 / W7900（gfx1100）。

## 计划方法

要回答的问题：

- 算子生成与验证在 AMD 后端能不能达到与原后端可比的正确率？
- Strix Halo、R9700 与 W7900 上单算子和 SGLang 端到端的加速比各是多少？
- 多后端抽象会不会让生成质量或调优空间明显变差？

第一步（不依赖大算力也能先做的）：

- 固定上游 KDA 版本并记录 commit，形成接口清单
- 先写算子正确性验证脚本的离线冒烟，不声称 AMD 性能
- 确认 AMD 算力后按同一基准跑单算子与端到端对照

## 验收判据

- [x] `python3 -m unittest discover -s tests -v` 输出 `OK`。
- [x] `python3 src/env_probe.py --output results/env_probe.json` 能生成报告（缺件如实列出）。
- [ ] 核心原型在真实数据或真实硬件上跑通，并有同口径对照数字。
- [ ] 全部结论能由仓库里的命令和原始结果复跑得到。

## 阻塞与所需资源

- AMD Strix Halo、R9700 或 W7900 算力（待向 Mentor 确认获取方式）
- 本机只有 NVIDIA 笔记本 GPU，不能代替 AMD 实测

探针会按 `topic_config.json` 逐项检查所需 Python 包、系统命令和本地数据路径，缺什么看探针输出，不凭印象判断。

## 赛程时间（官网公布）

- 报名截止：2027 年 1 月 10 日 18:00（北京时间），滚动初筛。
- 立项实战：初筛通过后至 2027 年 3 月上旬，期间与 Mentor 推进，并在魔搭社区与 GitHub 提交最终代码、模型/数据集、demo、复现说明、实验结果。
- 格造社合作专区课题因算力支持安排不同而单设专区，仍按赛事统一标准参评（见官网说明）。

## 来源说明

- 课题、Mentor、赛程来自赛事主页 https://modelscope.cn/active/AIHT2027（2026-12-14 读取）。
- 本仓为原创标准库探针实现，没有复制外部代码；后续引用上游实现会在此登记并固定版本。

## 许可证

MIT，见 `LICENSE`。
