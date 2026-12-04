# PhytoTE 发布包

**植物翻译效率（TE）预测：从 gene × condition 的 TPM 矩阵 + mRNA 序列，直接得到 gene × condition 的预测 TE 矩阵。**

这个文件夹是可直接运行的完整发布包，约 **445 MB**，包含：

| 目录 | 内容 | 大小 |
|---|---|---:|
| `PhytoTE/` | 深度模型代码：mRNABERT + marker panel + 矩阵推理 | ~1.3 MB |
| `PhytoTE_ML/` | 传统机器学习基线（122 维手工特征 + sklearn） | ~2.4 MB |
| `weights/final_main_markers/` | 主模型权重 `best.pt`（已含完整 mRNABERT backbone） | 441 MB |
| `weights/ml_baseline/` | 传统 ML 基线模型 `best.joblib` + 指标 | 5.8 MB |
| `PhytoTE/models/mRNABERT/` | 只需 config / tokenizer / 自定义模型代码，**不含 435 MB 预训练 bin** | ~100 KB |
| `examples/` | 80 个拟南芥基因的真实 demo 输入与预测结果 | ~330 KB |

> `best.pt` 里已经保存了全部 mRNABERT 权重，所以下载包**不需要**再单独下载 435 MB 的 mRNABERT 预训练权重；加载时代码会跳过重复权重。

> **本 GitHub 仓库包含完整可运行内容。** 因 GitHub 单文件 100 MB 限制，主模型权重
> `best.pt` 已拆分为 `best.pt.part-00` … `best.pt.part-04`，首次使用前先合并并校验：
>
> ```bash
> cd weights/final_main_markers
> bash reconstruct_best_pt.sh        # Linux / macOS / Git Bash
> # Windows PowerShell:
> # powershell -ExecutionPolicy Bypass -File weights\final_main_markers\reconstruct_best_pt.ps1
> ```
>
> 合并后脚本会自动做 SHA-256 校验。也可以从 **Releases → `PhytoTE_release_v1.0.zip`**
> 直接下载完整包（无需合并）。

---

## 1. 环境

推荐 Linux + Python 3.8–3.10，有 GPU 更快（CPU 也能跑）。

```bash
cd PhytoTE
python -m venv .venv && source .venv/bin/activate   # 或 conda create -n phytote python=3.10
pip install -r requirements.txt
```

`transformers` 必须用 **4.32.0**（mRNABERT 自定义代码按这个版本写的）。

---

## 2. 一键运行（新环境）

```bash
bash quickstart.sh
```

它会自动创建 `.venv`、安装依赖并跑 demo。已装好依赖时：

```bash
PHYTOTE_NO_VENV=1 PHYTOTE_NO_INSTALL=1 bash quickstart.sh
```

也可以手动分步：

```bash
pip install -r requirements.txt
bash run_demo.sh
# 指定解释器 / GPU：
PY=/path/to/python DEVICE=cuda bash run_demo.sh
```

预期输出：

```
== PhytoTE (deep model) ==
[PhytoTE] 80 genes scored
[PhytoTE] Pearson r = 0.6853
[PhytoTE] RMSE      = 0.8373
[PhytoTE] output -> examples/demo_predicted_te.tsv
== PhytoTE_ML (hist-GBDT baseline) ==
[PhytoTE_ML] Pearson r = 0.6254
[PhytoTE_ML] RMSE      = 0.9832
[PhytoTE_ML] output -> examples/demo_ml_predicted.tsv
```

demo 用的是真实数据（拟南芥，条件 `GSE104028|col0aseq`，80 个基因）。单条 demo 的数值只用于确认环境正确，
论文指标以完整测试集为准（PhytoTE：R² = 0.534，Pearson = 0.731）。

---

## 3. 用自己的数据做矩阵推理

```bash
python PhytoTE/scripts/predict_matrix.py \
    --output_dir weights/final_main_markers \
    --sequences my_sequences.tsv \
    --tpm my_tpm_matrix.tsv \
    --markers PhytoTE/data/translation_markers.tsv \
    --out my_predicted_te.tsv
```

输入格式：

**`my_sequences.tsv`** — 每个转录本的三个区域：

```
tx_id	utr5_sequence	cds_sequence	utr3_sequence
AT1G02580	...	...	...
```

也支持 RiboNN 格式：`tx_id, tx_sequence, utr5_size, cds_size`。

**`my_tpm_matrix.tsv`** — 宽表（基因 × 条件）：

```
tx_id	cond_A	cond_B
AT1G02580	12.3	8.7
```

长表加 `--format long --gene-col ... --condition-col ... --value-col ...`。

**markers**：

- 条件已经在 `PhytoTE/data/translation_markers.tsv` 里：直接 `--markers` 指过去。
- **新物种 / 新条件**：用 ortholog 表从 TPM 矩阵里自动推导 marker panel：

```bash
python PhytoTE/scripts/predict_matrix.py \
    --output_dir weights/final_main_markers \
    --sequences my_sequences.tsv \
    --tpm my_tpm_matrix.tsv \
    --orthologs PhytoTE/data/translation_panel/orthologs_all.tsv \
    --species my_species \
    --out my_predicted_te.tsv
```

单表推理（每行一个 gene × condition）：

```bash
cd PhytoTE
python -m src.predict \
    --output_dir ../weights/final_main_markers \
    --input ../examples/demo_pairs.tsv \
    --output ../examples/demo_pairs.pred.tsv
```

主模型在独立测试集上：**R² = 0.534，Pearson = 0.731，Spearman = 0.679**（83,047 个 cell）。

---

## 4. 传统机器学习基线 PhytoTE_ML

`PhytoTE_ML/` 用 122 维手工序列特征 + TPM，训练 ridge / random forest / GBDT 等 sklearn 模型。

```bash
cd PhytoTE_ML

# 训练 + 评估（需要训练表，见第 5 节）
python -m src.train --data /path/to/te_combined.tsv --output_dir ../weights/ml_baseline

# 用训练好的模型推理
python -m src.predict \
    --output_dir ../weights/ml_baseline \
    --input /path/to/te_combined.tsv \
    --output predictions.tsv

# 复现论文中的消融 / 重要性分析
python -m src.analyze --data /path/to/te_combined.tsv --out_dir results
```

发布包已经附带 `weights/ml_baseline/best.joblib`（hist-GBDT，5.8 MB），可以直接推理；
重新训练时用上面的 `src.train` 命令即可（CPU 约 1 分钟）。

---

## 5. 数据说明（重要）

发布包**不包含** 230 GB 的 frozen-BERT 缓存、14 GB 训练 checkpoint 和 1.1 GB 训练表。做**推理不需要它们**——只需要本包的权重、你的序列和 TPM 矩阵。

如果要**重新训练**，需要：

| 文件 | 大小 | 用途 |
|---|---:|---|
| `te_combined_pair_k3.tsv` | ~1.1 GB | 555k 个 (gene, condition) 训练表 |
| `te_combined.tsv` | ~429 MB | PhytoTE_ML 使用的同源数据 |
| `bert_cache_blocks/` | ~230 GB | 可选，冻结 backbone 的 token 缓存，加速训练 |
| `data/ref/` | ~143 MB | 构建 marker panel 的 proteome / gene length |

数据请从论文配套仓库（Zenodo / 学校网盘）下载后放到 `PhytoTE/data/`；`README` 中路径可按需修改。训练脚本：

```bash
cd PhytoTE
bash run_full.sh          # 主模型
bash run_finetune.sh      # 解冻 backbone 微调
bash run_loso.sh          # 留一物种评估
```

---

## 6. 引用与许可

- 模型：PhytoTE（matrix → matrix TE prediction，marker-panel condition features）。
- 序列 backbone：[mRNABERT](https://github.com/yyly6/mRNABERT)（Apache-2.0）。
- 使用前请遵守各上游数据集的许可；`PhytoTE/data/translation_panel/` 中的 marker panel 与 ortholog 表随代码提供。
