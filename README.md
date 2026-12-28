# PromptBERT 课程设计：可复核的小规模复现

题目：**PromptBERT句向量表示复现与对比分析**。主论文为 EMNLP 2022 的 PromptBERT；不是原论文完整规模复现。实际进度读 `artifacts/progress.json`，最终指标以 `artifacts/analysis/summary.json` 为准。没有完成的运行不会写入正式完成结果。

## GitHub 版包含什么

仓库包含实验脚本、文档、训练日志和汇总指标。不包含基础模型、训练检查点、第三方网页快照、逐句预测及含原始评测句子的分析摘要。下文的快速核查需要本地完整归档，仅克隆本仓库不能通过预测文件校验。本仓库的脚本目录实际名为 `scritpts/`（历史拼写）；执行下文命令时请使用实际路径。下文提到的依赖清单和报告构建工具不在此应用程序目录中。

## 自建训练数据集

本项目自行构建的是 **10 万条无标签英文训练句子子集**，不是从零采集或人工标注的新语料。原始数据来自 `princeton-nlp/datasets-for-simcse` 的 `wiki1m_for_simcse.txt`（维基百科英文句子）；来源版本、下载地址和文件校验值见 [资源记录](artifacts/sources/assets.json)。

| 构建阶段 | 结果 |
|---|---:|
| 原始句子行 | 1,000,000 |
| 规范空白后移除的空行 | 0 |
| 移除的重复句子 | 26,008 |
| 去重后保留的非空句子 | 973,992 |
| 最终训练子集 | 100,000 |

构建脚本先将连续空白规范为单个空格，去重时保留每句第一次出现的位置；再用 `numpy.random.default_rng(42).permutation` 打乱去重后的句子，取前 100,000 条，并保存其在原始语料中的零起始行号。训练文件是 UTF-8 JSON 字符串数组，不含人工标签。SimCSE、PromptBERT 和去噪消融共享同一子集和样本顺序；各次训练的随机种子不改变抽样结果。未微调的 BERT 基线不使用该子集训练。

- **仓库已提交：**[构建清单](data/manifest.json)记录原始语料、抽样结果和行号索引的 SHA-256；[原始行号索引](data/original-line-indices.npy)可用于追溯抽样结果。原始语料与训练句子文本未提交到 GitHub。
- **本地生成：**获取语料后运行 `python scritpts/experiment.py prepare`，生成 `data/processed/train-100000.json`、`data/processed/manifest.json` 和 `data/processed/original-line-indices.npy`。若要复现已发布的实验结果，请对照仓库中的构建清单核验哈希。
- **独立评测：**训练子集不提供相似度标签。评测使用 SentEval 的公开有标签数据：STS12–16、STS-B 和 SICK-R 共七项任务；后两项的最终指标使用测试集。各任务与切分的条数见 [评测清单](data/eval-manifest.json)。

## 环境与已有证据

- 使用现成的 `promptbert` Conda 环境；不要在 base 安装。
- 本机解释器：`E:\minicoda\envs\promptbert\python.exe`。
- 环境说明与原始截图：`ENVIRONMENT.md`、`artifacts/environment/`。
- CUDA 版 PyTorch 必须先单独安装：`pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128`。
- 基础依赖：`requirements-environment.txt`；报告补充依赖：`pymupdf==1.25.5`；最终快照 `requirements-final.txt` 含 `torch==2.7.1+cu128`，不可假设默认 PyPI 可以解析该 CUDA 构建。
- 固定 CPU/软件重建后仍不承诺跨 GPU 或跨驱动逐位相同。

## 快速核查（不训练、不下载）

在 Anaconda Prompt 中：

```bat
conda activate promptbert
cd /d "E:\machine learning"
python scripts\quick_check.py
```

归档包中使用其 `1、应用程序` 为当前目录。快速核查只检查已有 8 个模型结果、7 项任务、预测哈希和自动验证状态，不宣称重新训练过。

## 获取与重跑

```bat
python scripts\bootstrap_sources.py
python scripts\prepare_assets.py
python scripts\experiment.py prepare
python scripts\evaluate.py --manifest
python scripts\run_all.py
```

1. `bootstrap_sources.py` 获取固定提交的官方前向代码；见 `THIRD_PARTY.md`。PromptBERT 根目录没有明确许可证，不将该仓库直接打包再分发。需要本机 Git 和互联网。
2. `prepare_assets.py` 下载固定 revision 模型及官方路线的 Wikipedia/SentEval 数据，并保存 URL/字节数/SHA256；原始数据约 200MiB，基础模型约 421MiB。已有模型文件按固定快照复用。
3. `prepare` 按上文规则重建固定的 10 万句训练子集；重跑训练前请先核对生成的构建清单。
4. `run_all` 先真实测速，按 PLAN.md 规则选规模并顺序训练/评测。已完成的最终运行会跳过；这是避免重复运行，不是中途断点续训。任何失败会保留日志并将 `progress.json` 标记 failed。
5. **从头重跑**时先备份并移走 `artifacts/runs/`、`artifacts/results/`、`artifacts/benchmark/`，不要覆盖课程原始证据。重跑前请预留约 15GiB 磁盘，单卡约一天预算。

只重跑一个最终检查点评测：

```bat
python scripts\evaluate.py --method promptbert --seed 42
python scripts\analyze.py
python scripts\verify_experiment.py
```

评测需要原始数据、本地基础模型和固定官方源码；归档中的检查点保留原始类配置和 MLP，用本工程适配器加载，不要直接用默认 AutoModel 推断池化逻辑。

## 固定实验设计

- 四类方法：未微调 BERT 最后一层非特殊 token 均值；官方无监督 SimCSE；完整 PromptBERT；只关闭模板去噪的 PromptBERT。
- 三种训练方法共同 lr=3e-5、1 epoch、温度0.05、实际 batch32起测、总长64、**共同正文上限54**、AdamW（weight_decay=0）、线性衰减、无warmup、梯度裁剪1、AMP FP16训练/FP32评测。
- 真实测速：每种方法10步，前5步预热，后5步中位耗时，1.5安全系数，16小时训练预算；优先最大规模下7次训练，否则按计划退为3次核心训练。
- 本机已选10万句/batch32/7次矩阵：SimCSE和PromptBERT各42、2026、3407；消融42。主方法每次3125步，每锚点31负样本；不把梯度累积当负样本扩容。
- 完整方法保留模板偏置梯度和后缀位置对齐，官方训练长度偏置表50→65为唯一源码替换；两模板与论文路线一致。
- **最终 PromptBERT 推理不去噪且不经过训练MLP**，与官方 run.sh 的独立评测调用一致；不是训练器内部中途开发集分支。SimCSE推理原始CLS。
- STS12–16拼接所有有标签子任务算Spearman（STS13不含SMT）；STS-B/SICK-R用有标签test；七任务宏平均。指标乘100不是准确率。Pearson补充保存在JSON。
- 固定最终检查点，不据测试分数选择；仅开发集拟合案例分值线性映射。案例为改善最大2、退步最大2、其余PromptBERT误差最大2。STS-B配对bootstrap1000次仅反映固定模型的测试抽样不确定性。

## 文件导航

| 路径 | 内容 |
|---|---|
| `PLAN.md` / `ENVIRONMENT.md` | 原始执行计划和用户已有环境 |
| `THIRD_PARTY.md` | 官方来源、提交、许可和适配边界 |
| `scripts/experiment.py` | 抽样、输入、官方代码适配、测速与训练 |
| `scripts/evaluate.py` | 统一有标签STS评测与逐句预测 |
| `scripts/analyze.py` | 表格数字、方差、bootstrap、案例、结构图/曲线 |
| `scripts/verify_experiment.py` | 梯度、张量、位置、官方聚合、预算及哈希断言 |
| `scripts/capture_evidence.py` | 实际桌面GUI审阅截图，明确不是直播训练终端 |
| `scripts/build_report.py` | 原始封面XML复用、Word目录/PDF、实际分页审计 |
| `scripts/package_delivery.py` | 三目录课程归档、交付清单与文件哈希 |
| `artifacts/runs/*/` | 配置、逐步日志、最终检查点与完整训练状态 |
| `artifacts/results/*/` | 每模型七项指标和逐句余弦预测 |
| `artifacts/analysis/summary.json` | 正式报告数据唯一派生来源 |
| `artifacts/report/` | DOCX、PDF、Markdown、分页审计、逐页渲染 |

## 报告与归档重建

```bat
python scripts\build_report.py
python scripts\package_delivery.py
```

报告重建需要 Microsoft Word 桌面版 COM 和交互桌面（截图）。没有桌面权限时不得改用绘制“截图”冒充；没有Word导出则必须明确分页/PDF未验收。原始要求DOCX需放工程根目录，归档中已保留副本。

归档目录：`学号待填_姓名待填/`，包含 `1、应用程序/`、`2、复现的论文文件/`、`3、课程设计报告电子档案/`。原始数据因许可未全部确认不随包再分发；模型及必要许可证、最终检查点、结果、日志与索引/哈希附带。完整预测含公开评测句子，只供本地课程核查，公开前须复查许可与隐私。归档不包括无明确许可的PromptBERT仓库，按上述脚本获取即可。

## 提交前必须本人完成

- 填写封面：学院、专业、年级班别、学号、姓名、任课老师；重命名归档目录。
- 依据真实课程清单核对知识模块编号，不能照猜测填编号。
- 阅读报告及源码，核对每页渲染、原始结果与个人体会，确保能独立解释过程；遵守课程对辅助工具使用的要求。
- 核对最新截止时间；封面单面打印，其后双面。不代交、不虚构身份或公开仓库链接。
