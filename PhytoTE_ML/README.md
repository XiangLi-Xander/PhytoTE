# PhytoTE_ML

用**传统机器学习**（scikit-learn）从**手工特征 + RNA-seq 丰度（TPM）** 预测**翻译效率（TE）**。
数据与 [PhytoTE](../PhytoTE/) 完全一致（同一份 `te_combined.tsv` / `te_{ath,zma,cre}.tsv` /
`data/loso/*.tsv`），但序列侧不再是 mRNABERT，而是显式、可解释的手工特征 + 树模型。

- 输入：5'UTR / CDS / 3'UTR 三段序列 + 丰度（TPM）
- 输出：TE（标量，口径为 `log2(TE)`，与 PhytoTE 相同）
- 定位：PhytoTE 的**可解释基线**，用于回答“不做深度语言模型，只用传统特征能做到什么程度”，
  以及“哪些手工特征真正有用”。

## 目录结构

```
PhytoTE_ML/
├── README.md
├── requirements.txt
├── run.sh                       # train / analyze / loso / predict 包装
├── src/
│   ├── features.py              # 手工特征提取（122 维）
│   ├── feature_groups.py        # 特征 → 特征集合（用于消融）
│   ├── data.py                  # 读表、划分、特征缓存、设计矩阵
│   ├── models.py                # sklearn 模型库
│   ├── metrics.py               # MSE / RMSE / Pearson / Spearman / R²
│   ├── train.py                 # 训练 + 验证/测试评估
│   ├── predict.py               # 推理
│   ├── run_loso.py              # 留一物种（跨物种）评估
│   ├── analyze.py               # 主分析：散点 + 特征消融 + 特征重要性（并保存绘图输入）
│   ├── figures.py               # 绘图（RiboNN 风格：Arial、统一字号、600 dpi TIFF）
│   └── make_figures.py          # 只用保存的绘图输入重绘全部小图（无需重训）
└── results/                     # 指标与绘图输入
    └── data/                    # 绘图输入（散点坐标、消融分数、重要性），用于重绘
```

> 注：最终图（`results/*.tiff`）已挪至论文工作区 `../PhytoTE_paper/figures/fig2_ml_baseline/`，
> 作图方案（`src/figures.py` 等）同步复制到 `../PhytoTE_paper/figures/plotting/` 作为全项目统一方案。
> 本目录仍保留指标表、绘图输入与生成逻辑，可随时重绘。

## 手工特征（共 122 维）

| 特征集合 | 内容 |
| --- | --- |
| Abundance (TPM) | 原始 TPM、`log1p(TPM)` |
| Length | 三个区域长度、转录本长度、密码子数、区域占比 |
| UTR5 / CDS / UTR3 composition | 各区域 GC、A/C/G/T 频率、16 种二核苷酸频率、N 比例 |
| Codon usage | CAI、最优密码子比例、稀有密码子比例、ENC |
| Amino-acid composition | 20 种氨基酸频率、GRAVY 疏水性、芳香性 |
| Regulatory motifs | 5'UTR uORF 数 / ATG 密度 / 嘧啶尾、Kozak −3 与 +4、3'UTR polyA 信号 / ARE |
| Other | 终止密码子类型、模糊密码子比例 |

> **无泄漏**：CAI 的密码子权重由**训练集**的 CDS 统计得到（`features.cai_reference_from_counts`），
> 测试集只参与特征计算，不参与权重估计。
> 与 PhytoTE 一致，**不使用物种标签**（“不分物种”模型）。

## 模型

`ridge` / `elasticnet` / `random_forest` / `extra_trees` / `hist_gbdt`（默认主模型）/
`gbdt` / `svr` / `mlp`，均为 sklearn 实现。

## 环境

```bash
conda activate mrnabert          # 已装 scikit-learn / pandas / matplotlib
# 或：pip install -r requirements.txt
```

> 本机 `mrnabert` 环境已具备全部依赖（scikit-learn 1.3.2 + matplotlib 3.7.5）。

## 快速开始

```bash
cd PhytoTE_ML
export PY=/path/to/python

# 1) 主分析：训练 + 消融 + 重要性，保存绘图输入并出图 → results/
$PY -m src.analyze --data ../legacy/PhytoTE_v1/data/te_combined.tsv --out_dir results

# 1b) 只重绘全部小图（从 results/data 读取，无需重训）
$PY -m src.make_figures --data_dir results/data --out_dir results

# 2) 模型对比（同一套特征，比较不同回归器）
$PY -m src.train --data ../legacy/PhytoTE_v1/data/te_combined.tsv --output_dir runs/combined

# 3) 跨物种（留一物种）评估
$PY -m src.run_loso --loso_dir ../legacy/PhytoTE_v1/data/loso --output_dir runs/loso

# 4) 推理
$PY -m src.predict --output_dir runs/combined \
    --input ../legacy/PhytoTE_v1/data/te_combined.tsv --output runs/combined/predictions.tsv
```

也可用 `run.sh`（自动限制线程，见下）：

```bash
PYTHON=$PY ./run.sh analyze
PYTHON=$PY ./run.sh train
PYTHON=$PY ./run.sh loso
```

## 主分析（`src/analyze.py`）产出

对 **不分物种**（一个模型训全部物种）与 **分物种**（每物种一个模型）两种设定，**每张小图单独成图**。
所有图片统一使用 **Arial**、**同一字号（8 pt）**，仅保存为 **600 dpi TIFF**。

| 内容 | 单独小图 | 合并图 |
| --- | --- | --- |
| 预测 TE vs 实测 TE 密度散点（每个物种 + 合并各一张） | `scatter_<tag>_<key>.tiff`（key∈ath/zma/cre/all） | `fig1_scatter_<tag>.tiff` |
| 特征集合消融：R² 面板 | `ablation_<tag>_score.tiff` | `fig2_ablation_<tag>.tiff` |
| 特征集合消融：点阵 | `ablation_<tag>_dots.tiff` | 同上（合并版含两部分） |
| 排列重要性条形图 | `importance_<tag>_<unit>.tiff` | `fig3_importance_<tag>.tiff` |

其中 `<tag>` = `species_agnostic` 或 `per_species`；分物种模式的散点/重要性按 `ath`/`zma`/`cre` 分别出图。

另有：
- `results/ablation_*.tsv`：各配置的 R²、CI、p 值、分物种 R²
- `results/analysis_metrics.json`：全部指标
- `results/summary.md`：可读汇总表
- `results/data/`：**绘图输入**（散点坐标 `.npz`、消融分数 `.json`、重要性 `.csv`、`meta.json`）

### 绘图过程可复现

训练与绘图解耦：`analyze.py` 把每个面板所需的**原始数据**写入 `results/data/`，绘图逻辑集中在
`src/figures.py`。因此**不重训**也能重画全部图片：

```bash
python -m src.make_figures --data_dir results/data --out_dir results   # 重绘全部 TIFF
```

### 方法说明

- **划分**：沿用数据表自带的 `split` 列（`train`/`valid`/`test`）；模型在 `train+valid` 上拟合，在 `test` 上评估（不做超参调优，故验证集可直接并入训练）。
- **误差棒 / 显著性**：对测试集做 300 次自助重采样估计 R² 的 95% CI；配置间比较用同一批自助样本做**配对**检验。
- **特征重要性**：因 `HistGradientBoosting` 无内置 `feature_importances_`，统一用**排列重要性**（测试集，`scoring=r2`，8 次重复，最多 6000 行），并截断负值到 0。
- **线程**：`run.sh` 默认把 `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS` 限制为 8，避免在共享机器上与其他任务抢核。

## 输出文件（`runs/combined/`）

- `best.joblib`、`meta.json`：验证集 Spearman 最优模型及其特征/CAI 权重
- `metrics.json`、`summary.tsv`：各模型 valid/test 指标
- `predictions_test.tsv`、`feature_importance_<best>.csv`（若模型有内置重要性）

## 注意事项

- 首次运行会在 `runs/.feature_cache/` 缓存基础特征（每份数据约 35 MB），后续复用。
- 特征提取约 35 秒 / 4.8 万行（纯 CPU）。
- 训练集上若换新数据，请保证列名一致：`species, tx_id, utr5_sequence, cds_sequence, utr3_sequence, abundance, TE, split`。

## 可扩展方向

- 加入二级结构（RNAfold MFE）、uORF 序列细节、tRNA 适配指数（tAI）等特征。
- 用 `sklearn` 的 `StackingRegressor` / `VotingRegressor` 融合多模型。
- 把 `analyze.py` 的消融扩展到前向 / 后向选择，或 SHAP 解释。
