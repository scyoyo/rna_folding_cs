# Stanford RNA 3D Folding — Part 1 提交 + Part 2 扩展

在 **Google Colab** 上可运行的方案：优先完成 **Part 1**（反应性预测与提交），并预留 **Part 2**（3D/模板）扩展接口。

## 调研与参考文献

详见 **[RESEARCH.md](RESEARCH.md)**，包括：

- 三场竞赛概览：Stanford Ribonanza RNA Folding、Stanford RNA 3D Folding (Part 1)、Stanford RNA 3D Folding Part 2
- Ribonanza 第二名方案要点（Squeezeformer + GRU、BPP 作 attention bias、ALiBi、RibonanzaNet）
- 参考文献与 Part 1/Part 2 策略小结

## 快速开始（Colab）

1. 打开 **`colab_part1_part2.ipynb`**（可先上传到 Colab 或从本仓库 clone）。
2. 配置数据：
   - 使用 Kaggle API：在 Colab 中配置 Kaggle 密钥后，Notebook 会下载 `stanford-rna-3d-folding`（或 `stanford-ribonanza-rna-folding`）数据。
   - 或手动将 `train_data.csv`、`test_sequences.csv`、`sample_submission.csv` 上传到 `/content/data`。
3. 顺序运行：环境安装 → 数据准备 → Part 1 训练与推理 → 生成 `submission.parquet` 与 `reactivity_for_part2.npz`。
4. （可选）提交 Part 1：`kaggle competitions submit -c stanford-rna-3d-folding -f outputs/submission.parquet -m "..."`

## 本地 / 命令行

```bash
pip install -r requirements.txt

# 训练 + 推理 + 生成 Part 1 提交
python train_eval.py \
  --config config.yaml \
  --train_data data/train_data.csv \
  --test_data data/test_sequences.csv \
  --sample_submission data/sample_submission.csv \
  --output outputs/submission.parquet \
  --model_save outputs/model.pt \
  --export_for_part2 outputs/reactivity_for_part2.npz

# 仅推理（使用已有 model.pt）
python train_eval.py --config config.yaml --test_data data/test_sequences.csv \
  --output outputs/submission.parquet --model_save outputs/model.pt --skip_train
```

## 项目结构

- `RESEARCH.md` — 竞赛调研与参考文献  
- `colab_part1_part2.ipynb` — Colab 主流程（Part 1 + Part 2 占位）  
- `config.yaml` — 小 batch/轻量模型配置（适合 Colab T4）  
- `model.py` — 轻量 Transformer 反应性模型  
- `dataset.py` — 训练/测试 DataSet 与 collate  
- `train_eval.py` — 训练、推理、提交构建与 Part 2 导出  
- `requirements.txt` — 依赖  

## Part 2 扩展

Part 1 推理会生成 `reactivity_for_part2.npz`（每个 `sequence_id` 对应 `(L, 2)` 的 DMS/2A3 反应性）。在 Notebook 的「Part 2 扩展接口」单元格中可加载该文件，作为 3D 模板选择或坐标预测的输入。Part 2 具体评估格式请以 Kaggle 竞赛页为准。
