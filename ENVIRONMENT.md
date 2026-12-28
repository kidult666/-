# 课程实验基础环境

项目路径：`E:\machine learning`。Conda 安装目录：`E:\minicoda`。

## 使用方法

在桌面的 **Anaconda Prompt** 中执行：

```bat
conda activate promptbert
cd /d "E:\machine learning"
python scripts\verify_gpu.py
python scripts\verify_environment.py
```

环境隔离在 `E:\minicoda\envs\promptbert`，不在 base 环境安装实验依赖。

## 安装与验证记录

- 安装脚本：`scripts/install_environment.ps1`。
- 基础依赖：`requirements-environment.txt`；CUDA 版 PyTorch 通过官方 cu128 索引单独安装。
- 安装状态：`artifacts/environment/status.txt`（只有 `success` 才表示全部脚本检查通过）。
- 安装日志：`artifacts/environment/installation.log`。
- 最终现场复验日志：`artifacts/environment/final-verification.log`
- GPU 验证结果：`artifacts/environment/gpu-verification.json`。
- 依赖与文档验证结果：`artifacts/environment/package-verification.json`。
- 完成后生成：`environment.yml`、`requirements-lock.txt`。

验证包括 CUDA 矩阵运算及反向传播、离线随机小型 BERT 的 GPU 前向/反向、Spearman 计算、依赖导入和 DOCX 生成。小型随机 BERT 检查不等于预训练模型或论文实现已验证。


## 本次安装结果

基础环境安装和检查已通过，`status.txt` 为 `success`。PyTorch 为 `2.7.1+cu128`，CUDA 运行库为 12.8；RTX 5060 Laptop GPU 的矩阵运算和反向传播已实际通过。

首次检查发现 PyArrow 26.0.1 要求 NumPy 2，与固定的 NumPy 1.26.4 不兼容；已固定为 PyArrow 17.0.0，重新导入 Datasets、运行 `pip check` 和 BERT GPU 测试均通过。`error.txt`、`failure.png` 是首次失败的历史记录，不是当前状态。

`environment.yml` 和 `requirements-lock.txt` 是实际版本快照。重建时须先从官方 cu128 索引安装 PyTorch，再安装其余依赖；不要假设默认 PyPI 索引能找到带 `+cu128` 的版本。