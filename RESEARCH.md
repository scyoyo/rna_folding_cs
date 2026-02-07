# Stanford RNA Folding 竞赛调研与参考文献

## 一、竞赛概览

### 1. Stanford Ribonanza RNA Folding（历史竞赛）
- **链接**: https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding
- **任务**: 根据 RNA 序列预测**化学图谱（chemical mapping）**：每个位置的 **2A3** 与 **DMS** 反应性（reactivity），即两列连续值。
- **评估**: Mean Absolute Error (MAE)，预测值截断到 [0, 1]。
- **提交**: 每行对应一个 position ID，两列 `reactivity_DMS_MaP`、`reactivity_2A3_MaP`（或类似命名），常见格式为 parquet/csv。

### 2. Stanford RNA 3D Folding（Part 1）
- **链接**: https://www.kaggle.com/competitions/stanford-rna-3d-folding
- **背景**: 在 Ribonanza 与 **RibonanzaNet** 基础模型之后，面向 **RNA 全 3D 结构预测** 的下一步。
- **任务**: 与 Ribonanza 一脉相承，通常仍包含**反应性预测**（化学图谱）作为中间目标或直接提交目标；部分赛题可能同时涉及 2D 结构（碱基配对等）。
- **数据**: 来自 Eterna 等众包与实验化学图谱；组织方包括 Stanford、CASP16、RNA-Puzzles 等。

### 3. Stanford RNA 3D Folding Part 2
- **链接**: https://www.kaggle.com/competitions/stanford-rna-3d-folding-2
- **任务**: **RNA 全 3D 结构**预测（坐标或模板）。
- **公开信息**: 排行榜存在 **best_template_oracle.csv**（约 0.554），说明评估涉及**模板/ oracle** 类方法；Part 2 更侧重 3D 输出而非仅反应性。

---

## 二、获奖方案与关键思路

### Ribonanza RNA Folding 第二名（hoyso48）

- **Repo**: https://github.com/hoyso48/Stanford---Ribonanza-RNA-Folding-2nd-place-solution  
- **讨论**: https://www.kaggle.com/competitions/stanford-ribonanza-rna-folding/discussion/460316  

**要点**:
- **Squeezeformer + GRU head**：高效 Transformer 做序列编码，GRU 做回归头。
- **BPP 作为 attention bias**：用**碱基配对概率矩阵（bpp）**经简单 **Conv2DNet** 得到 bias，**直接加到 attention 矩阵**上，是方案最核心部分。
- **ALiBi 位置编码**：利于**长序列外推**，提高泛化。
- **加权损失**：按 **signal_to_noise** 加权，配合更长 epoch。
- **额外特征**（来自 OpenVaccine 等）：
  - CapR looptype
  - EternaFold MFE
  - 基于 EternaFold MFE 的 predicted looptype
  - BPP 统计特征：sum, nzero, max

**资源**: 单卡 RTX 4090，约 64GB RAM，24GB VRAM；5-fold × 4 seed 训练约 120 小时。

### RibonanzaNet（Part 1 基础模型）

- **论文**: He et al., “Ribonanza: deep learning of RNA structure through dual crowdsourcing”, 2024；biorxiv: 10.1101/2024.02.24.581671  
- **官网**: https://ribonanza.stanford.edu/about  
- **代码**:  
  - https://github.com/Shujun-He/RibonanzaNet（训练与推理）  
  - https://github.com/DasLab/KaggleRibonanza  

**要点**:
- **Pairwise / 2D 表示**：序列 token 嵌入 + **pair representation**（类似 AlphaFold 的 pair 流），Triangular multiplicative updates、可选 triangular attention。
- **输出**: 每个位置 2 维（2A3、DMS 反应性）；可与 2D 结构、degradation、dropout 等 fine-tune 模型配合。
- **推理**: 序列 → 模型 → 反应性；`make_submission.py` 将预测转为 `reactivity_DMS_MaP` / `reactivity_2A3_MaP` 的提交格式。

### Part 2 与 3D / 模板

- 排行榜 “best_template_oracle” 表明 Part 2 评估与**模板或 oracle 3D 结构**相关。
- 合理路线：**Part 1 的反应性（+ 可选 2D/bpp）→ 用于 3D 建模或模板选择**，便于同一套 pipeline 先跑 Part 1 再扩展 Part 2。

---

## 三、参考文献（可直接引用）

1. **Squeezeformer**  
   Sehoon Kim et al., “Squeezeformer: An Efficient Transformer for Automatic Speech Recognition”, arXiv:2206.00888, 2022.  
   https://doi.org/10.48550/arXiv.2206.00888  

2. **ALiBi**  
   Ofir Press, Noah A. Smith, Mike Lewis, “Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation”, arXiv:2108.12409, 2022.  
   https://doi.org/10.48550/arXiv.2108.12409  

3. **Ribonanza / RibonanzaNet**  
   He et al., “Ribonanza: deep learning of RNA structure through dual crowdsourcing”, 2024.  
   https://www.biorxiv.org/content/10.1101/2024.02.24.581671v1  

4. **RNA 化学图谱与结构**  
   - Multidimensional chemical mapping: *Quarterly Reviews of Biophysics* 等。  
   - PAIR-MaP、Nano-DMS-MaP 等直接碱基配对/长读长化学图谱方法（PNAS, Nature Methods）可用于理解数据与评估。  

5. **OpenVaccine / Eterna**  
   - CapR、EternaFold 等工具在 Ribonanza 讨论与开源方案中常被用作额外特征。  

---

## 四、方案策略小结

| 目标 | 做法 |
|------|------|
| **Part 1 优先提交** | 用 RibonanzaNet 或“轻量 Transformer + 反应性头”，在 Part 1 数据上训练/微调，生成规定格式的 reactivity 提交（parquet/csv）。 |
| **兼顾 Part 2** | 同一模型输出反应性（及可选 bpp/2D）；预留接口：将反应性/bpp 作为 3D 模块或模板选择的输入，便于后续接 Part 2 的 3D 或 template oracle 流程。 |
| **Colab 可行** | 小 batch、适当减小模型（层数/宽度）、可选混合精度；不依赖 64GB RAM，用 T4/有限显存即可跑通推理与小规模训练。 |

本仓库中的 Colab 方案按上述思路实现：**先完成 Part 1 反应性预测与提交，并预留 Part 2 扩展入口**。
