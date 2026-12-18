# SentinelAI：基于多策略改进麻雀搜索算法与 LightGBM 的网络入侵检测系统

> 《人工智能》选修课期末课程论文配套项目 · 华南农业大学 数学与信息学院（软件学院）
>
> 代码仓库：<https://github.com/luoliwei1011/sentinelai-nids>

SentinelAI 是一个面向网络入侵检测（NSL-KDD 五分类：Normal / DoS / Probe / R2L / U2R）的算法研究 + 全栈系统实现。
项目提出 **MISSA（多策略改进麻雀搜索算法）**，将 **特征子集选择** 与 **LightGBM 超参数 / 类别权重** 编码到同一 48 维连续搜索空间进行联合优化，
并提供 FastAPI 后端与 ECharts 前端，实现单条检测、批量检测、TreeSHAP 可解释分析与优化过程可视化。

---

## ✨ 功能特性

- **MISSA 联合优化**：Tent 混沌映射 + 反向学习初始化、非线性自适应权重、自适应 t 分布变异 + 贪婪选择；一次寻优同时得到最优特征子集与 LightGBM 超参数。
- **类别感知适应度**：保留全部 U2R、上采样 R2L/Probe 的分层验证集，以宏平均 F1 与特征规模惩罚构造适应度，缓解类别极度不平衡。
- **完整对比实验**：PSO / GWO / WOA / SSA / MISSA 五种优化算法（各 5 次独立运行）+ 逐项消融 + 6 种分类模型对比。
- **可解释检测**：基于 LightGBM 内置 `pred_contrib`（TreeSHAP）输出单条流量的特征贡献与处置建议。
- **可视化平台**：总览仪表盘、实时检测、批量检测（CSV 上传 / 测试集抽样 / 结果导出）、优化过程与对比，前端零外部依赖，可离线演示。
- **一键复现**：`python reproduce.py` 串联数据下载、预处理、优化、评估与绘图。

## 📸 系统界面

| 总览仪表盘 | 实时检测与 SHAP 解释 |
| --- | --- |
| ![overview](docs/screenshots/overview.png) | ![detect](docs/screenshots/detect.png) |

| 批量检测分析 | 优化过程与对比 |
| --- | --- |
| ![batch](docs/screenshots/batch.png) | ![opt](docs/screenshots/opt.png) |

## 📁 项目结构

```text
nids_project/
├── app/
│   ├── main.py                 # FastAPI 后端：总览 / 单条检测 / 批量检测 / 导出
│   └── static/                 # 前端单页应用（HTML + CSS + ECharts）
├── src/
│   ├── download_data.py        # 下载 NSL-KDD 数据集
│   ├── data.py                 # 数据解析、标签归并、独热编码
│   ├── problem.py              # 联合编码/解码、类别感知适应度函数
│   ├── optimizers.py           # PSO / GWO / WOA / SSA / MISSA（含消融变体）
│   ├── optimize.py             # 多进程并行优化实验
│   └── train_eval.py           # 最终模型、基线对比、消融评估、SHAP
├── results/                    # 实验结果 JSON（opt_runs / experiments）
├── models/                     # 训练产物 missa_lightgbm.joblib
├── data/                       # NSL-KDD 原始数据与缓存
├── paper/                      # 论文正文、插图生成与 docx 构建脚本
├── tools/                      # Playwright 截图 / 演示视频录制脚本
├── reproduce.py                # 一键复现实验
├── requirements.txt
└── LICENSE
```

## 🚀 快速开始

### 1. 安装依赖

```bash
python -m pip install -r requirements.txt
```

### 2. 下载数据并复现实验

```bash
python reproduce.py            # 完整实验（约 30 分钟，22 核 CPU）
python reproduce.py --fast     # 快速跑通流程（小种群，仅用于功能验证）
```

也可以分步执行：

```bash
python src/download_data.py
python src/data.py
python -m src.optimize --workers 5 --pop 20 --iters 30 --jobs 1
python src/train_eval.py
python paper/make_figs.py
```

### 3. 启动系统

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

浏览器访问 <http://127.0.0.1:8000>。

## 🧠 方法简介

### 联合编码（48 维）

| 维度 | 编码对象 | 范围 | 映射 |
| --- | --- | --- | --- |
| 1–41 | 原始特征选择掩码 | {0,1} | x > 0.5 选中 |
| 42 | num_leaves | [8, 64] | round(8 + 56x) |
| 43 | min_child_samples | [5, 80] | round(5 + 75x) |
| 44 | feature_fraction | [0.5, 1.0] | 0.5 + 0.5x |
| 45 | bagging_fraction | [0.6, 1.0] | 0.6 + 0.4x |
| 46 | lambda_l2 | [1e-3, 10] | 10^(-3 + 4x) |
| 47 | learning_rate | [0.02, 0.20] | 0.02 + 0.18x |
| 48 | 类别权重策略 | {None, balanced} | x > 0.5 启用 balanced |

### 适应度函数

```text
f(x) = 1 − MacroF1_val(x) + 0.02 × N_sel(x) / 41
```

### MISSA 三项改进

1. **Tent 混沌映射 + 反向学习（OBL）初始化**：生成 N 个混沌个体与 N 个反向个体，评估 2N 个个体后择优，提高初始种群多样性与覆盖度。
2. **非线性自适应权重** `w(t) = 1 − 0.6(t/T)²`：作用于发现者与跟随者的位置更新，前期保持探索步长、后期收缩步长以精细开发。
3. **自适应 t 分布变异 + 贪婪选择**：每轮以当前最优个体为基向量生成 10 个变异体，自由度 `df = 1 + t`、尺度 `0.15(1−0.5t/T)`（前期近似柯西、后期近似高斯），随机掩码概率 0.2，优于最差个体时替换并同步更新全局最优。

## 📊 实验结果

<!-- RESULTS:BEGIN -->
> 以下数据由 `python src/train_eval.py` 在 NSL-KDD（KDDTrain+ 125 973 条训练、KDDTest+ 22 544 条独立测试）上实际运行得到，原始记录见 `results/experiments.json`。

### 1. 最优模型（MISSA-LightGBM，优化种子 3）

| 指标 | 数值 |
| --- | --- |
| Accuracy | **76.08%** |
| Macro-F1 | **57.54%** |
| Macro-Precision / Macro-Recall | 79.59% / 53.78% |
| FPR / FNR | 3.02% / 36.97% |
| 选中特征 | 19 个原始特征（编码后 21 维，较 122 维压缩 82.8%） |
| 适应度 / 最优迭代 | 0.0315 / 85 轮 |
| 单条推理时延 | 0.071 ms（CPU） |
| 最优超参数 | num_leaves=18, min_child_samples=55, feature_fraction=0.792, bagging_fraction=0.921, lambda_l2=0.0336, learning_rate=0.161, class_weight=None |

### 2. 分类模型对比（同一 KDDTest+ 测试集）

| 模型 | Accuracy | Macro-P | Macro-R | Macro-F1 | FPR | FNR |
| --- | --- | --- | --- | --- | --- | --- |
| 决策树 | 0.7597 | 0.8106 | 0.5316 | 0.5593 | 0.0370 | 0.3687 |
| 朴素贝叶斯 | 0.4136 | 0.4885 | 0.4042 | 0.2985 | 0.4782 | 0.4626 |
| SVM | **0.7752** | 0.7721 | 0.5358 | 0.5561 | 0.0314 | **0.3150** |
| 随机森林 | 0.7532 | **0.8183** | 0.4914 | 0.5005 | **0.0259** | 0.3932 |
| LightGBM（默认） | 0.7732 | 0.6877 | 0.5361 | 0.5329 | 0.0292 | 0.3308 |
| **MISSA-LightGBM** | 0.7608 | 0.7959 | **0.5378** | **0.5754** | 0.0302 | 0.3697 |

MISSA-LightGBM 的 Macro-F1 与 Macro-Recall 为六种模型最优；Macro-F1 较默认参数 LightGBM 提升 4.25 个百分点，准确率与默认 LightGBM 接近（低 1.24 个百分点），代价是 FNR 略高。

### 3. 优化算法对比（各 5 次独立运行；消融变体各 3 次）

| 算法 | 平均适应度 | 标准差 | 最低适应度 | 平均耗时/s | 适应度评估次数 |
| --- | --- | --- | --- | --- | --- |
| PSO | 0.0371 | 0.0020 | 0.0348 | 459 | 620 |
| GWO | 0.0363 | 0.0025 | 0.0348 | 420 | 620 |
| WOA | 0.0378 | 0.0017 | 0.0350 | 466 | 620 |
| SSA | 0.0404 | 0.0034 | 0.0365 | 641 | 620 |
| **MISSA** | 0.0377 | 0.0039 | **0.0315** | 974 | 940 |
| SSA-TO | 0.0393 | 0.0027 | 0.0372 | 578 | 640 |
| SSA-AW | 0.0404 | 0.0034 | 0.0364 | 533 | 640 |

- MISSA 取得全部 26 次运行中的最低适应度 0.0315，且是唯一低于 0.032 的解；受单次评估噪声影响，Friedman 检验 χ²=4.96、p≈0.291，平均收敛水平与对比算法接近，优势体现在最低解质量上。
- 消融（按最优个体解码后在同一测试集评估）：

| 变体 | 最优适应度 | Accuracy | Macro-F1 | 选中原始特征数 |
| --- | --- | --- | --- | --- |
| SSA | 0.0365 | 0.7927 | 0.6403 | 23 |
| SSA-TO | 0.0372 | 0.7547 | 0.5775 | 25 |
| SSA-AW | 0.0364 | 0.7613 | 0.5890 | 26 |
| MISSA | **0.0315** | 0.7608 | 0.5754 | **19** |

  三项改进叠加后适应度单调下降、选中特征数最少，但测试集 Macro-F1 并不随适应度单调上升——说明适应度与测试指标在类别极度不平衡下存在一定偏差，论文第 3.5 节对此作了讨论。
- 每类表现（MISSA-LightGBM）：Normal F1 0.789、DoS 0.860、Probe 0.682、R2L 0.273、U2R 0.273；R2L/U2R 召回率偏低是主要短板。
- 特征重要度前列：`src_bytes`(0.378)、`same_srv_rate`(0.175)、`diff_srv_rate`(0.087)、`dst_host_srv_diff_host_rate`(0.076)；全局 SHAP 前列：`src_bytes`、`dst_bytes`、`protocol_type`、`dst_host_rerr_rate`。
<!-- RESULTS:END -->

## 🔌 REST API

| 接口 | 方法 | 说明 |
| --- | --- | --- |
| `/api/overview` | GET | 数据集统计、模型指标、算法对比、混淆矩阵、收敛曲线、特征重要度 |
| `/api/samples?label=DoS` | GET | 从 KDDTest+ 随机返回指定类别的原始样本 |
| `/api/predict` | POST | 单条检测：`{"features": {41 维字段}}` → 类别、概率、风险等级、TreeSHAP 贡献、处置建议 |
| `/api/batch` | POST | `{"use_test": 300}` 对 KDDTest+ 抽样批量检测 |
| `/api/batch/file` | POST | 上传 CSV（含 41 维原始特征列）批量检测 |
| `/api/batch/download/{id}` | GET | 导出批量检测结果 CSV |

## 📄 论文与演示

- 课程论文：`学号_姓名_基于多策略改进麻雀搜索算法与LightGBM的网络入侵检测方法.docx` 及同名 `.pdf`（桌面）
- 演示视频：`SentinelAI_项目演示.mp4`（桌面，约 26 秒，覆盖总览 / 实时检测 / 批量检测 / 优化对比 / 关于五个页面）
- 论文构建：`python paper/build_docx.py` 生成 docx，`paper/docx2pdf.ps1` 调用 Word 导出 PDF，`paper/render_preview.py` 逐页渲染预览
- 论文中引用的所有实验数据均由本仓库代码实际运行得到。

## 📚 主要参考文献

1. Xue J, Shen B. A novel swarm intelligence optimization approach: sparrow search algorithm[J]. Systems Science & Control Engineering, 2020, 8(1): 22-34.
2. Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting decision tree[C]//NeurIPS, 2017: 3146-3154.
3. Tavallaee M, Bagheri E, Lu W, et al. A detailed analysis of the KDD CUP 99 data set[C]//IEEE CISDA, 2009: 1-6.
4. Lundberg S M, Lee S I. A unified approach to interpreting model predictions[C]//NeurIPS, 2017: 4765-4774.

## 📜 License

MIT License，详见 [LICENSE](LICENSE)。
