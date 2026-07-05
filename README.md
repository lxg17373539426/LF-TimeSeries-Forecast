<div align="center">

# LFTimeSeries: 时间序列负荷预测模型

基于 **Phi-3.5-mini** 的三阶段训练时间序列预测模型（预训练 → SFT 微调 → GRPO 强化学习）

[![modelscope](https://img.shields.io/badge/ModelScope-LFmodel--Base-blue)](https://www.modelscope.cn/models/luxiaoguo123/LFmodel-Base)
[![modelscope](https://img.shields.io/badge/ModelScope-LFmodel--GRPO-blue)](https://www.modelscope.cn/models/luxiaoguo123/LFmodel-GRPO)

</div>

## 简介

本项目将时间序列建模为一种"外语"，通过在大语言模型上进行持续预训练、指令微调和强化学习三个阶段，让模型学会预测时间序列数值。基座模型为 Phi-3.5-mini（3.8B），通过 QLoRA 进行高效训练，并扩展词表新增 9948 个时序 token（`###x.xxxx###` 格式），使模型能直接输出离散化的数值序列。

本项目是在 [ChatTime](https://github.com/ForestsKing/ChatTime) 的基础上进行修改和优化而来。

## 模型地址

| 模型 | 平台 | 地址 |
|------|------|------|
| 预训练模型 (LFmodel-Base) | ModelScope | https://www.modelscope.cn/models/luxiaoguo123/LFmodel-Base |
| 强化学习模型 (LFmodel-GRPO) | ModelScope | https://www.modelscope.cn/models/luxiaoguo123/LFmodel-GRPO |

## 项目结构

```
LFTimeSeries/
├── model/
│   └── model.py              # 推理封装类 LFTimeSeries
├── utils/
│   ├── tools.py              # Discretizer + Serializer（数值离散化与序列化）
│   └── prompt.py             # Prompt 模板
├── training/
│   ├── pretrain.py           # 阶段一：持续预训练
│   ├── finetune.py           # 阶段二：指令微调（SFT）
│   ├── grpo_train.py         # 阶段三：GRPO 强化学习
│   ├── eval_pretrain.py      # 预训练评估
│   ├── eval_finetune.py      # 微调评估
│   ├── eval_grpo.py          # GRPO 评估
│   ├── filter_prediction_data.py  # 数据过滤（提取纯 prediction 样本）
│   ├── prepare_grpo_data.py  # GRPO 数据准备
│   ├── filter_grpo_data.py   # GRPO 数据清洗
│   ├── merge_adapters.py     # LoRA 合并脚本
│   ├── validate_merged.py    # 合并模型验证
│   ├── pretrain_phi35.sh     # 预训练启动脚本
│   ├── finetune.sh           # 微调启动脚本（V1，混合数据）
│   ├── finetune_v2.sh        # 微调启动脚本（V2，纯 prediction 数据）
│   └── grpo_train.sh         # GRPO 训练启动脚本
├── dataset/
│   ├── grpo_train_clean.json # GRPO 训练集（1948 条）
│   ├── grpo_eval_clean.json  # GRPO 评估集（267 条）
│   ├── PTF.csv               # PTF 数据集
│   ├── Traffic.csv           # Traffic 数据集
│   └── TSQA.csv              # 时间序列问答数据集
├── tests/
│   └── test_grpo_reward_and_data.py  # GRPO reward 和数据过滤测试
├── requirements.txt
└── README.md
```

## 训练流程

### 阶段一：持续预训练（Pretrain）

- **基座模型**：Phi-3.5-mini（vocab 32064）
- **训练数据**：ChatTime-1-Pretrain-1M.csv（100 万条时间序列语料）
- **训练方法**：QLoRA（4bit nf4 量化 + LoRA r=16, alpha=32）
- **训练配置**：2 epoch / 32000 steps / lr 2e-4
- **词表扩展**：新增 9948 个时序 token，vocab 32064 → 42012
- **效果**：数值 token loss 下降 54.89%（22.38→10.10），Parse Rate 96%

```bash
cd training
bash pretrain_phi35.sh
```

### 阶段二：指令微调（SFT）

- **基线**：预训练模型（base + pretrain LoRA）
- **训练数据**：51,200 条纯 prediction 样本（从 100K 混合数据中筛选）
- **训练配置**：2 epoch / 1600 steps / lr 2e-4
- **效果**：Parse Rate 100%，Valid Token Rate 94%，MAE 0.190

```bash
cd training
bash finetune_v2.sh
```

### 阶段三：GRPO 强化学习

- **基线**：微调模型（base + pretrain LoRA + finetune-v2 LoRA）
- **训练数据**：1,948 条 (prompt, target) 对
- **训练配置**：1 epoch / 250 steps / lr 5e-6 / num_generations=4 / beta=0.01 / temperature=0.7
- **Reward 设计**：accuracy + length + format - noise - repetition - response_marker
- **效果**：MAE 0.113（从 0.190 降低），Distinct-2 0.783（从 0.060 提升）

```bash
cd training
bash grpo_train.sh
```

## 使用方法

### 零负荷预测

```python
import numpy as np
import pandas as pd
from model.model import LFTimeSeries

dataset = "Traffic"
hist_len = 120
pred_len = 24
model_path = "luxiaoguo123/LFmodel-GRPO"

df = pd.read_csv(f"./dataset/{dataset}.csv")
hist_data = np.array(df["Hist"].apply(eval).values.tolist())[:, -hist_len:][0]
pred_data = np.array(df["Pred"].apply(eval).values.tolist())[:, :pred_len][0]

model = LFTimeSeries(hist_len=hist_len, pred_len=pred_len, model_path=model_path)
out = model.predict(hist_data)
```

### 上下文引导预测

```python
import numpy as np
import pandas as pd
from model.model import LFTimeSeries

dataset = "PTF"
hist_len = 120
pred_len = 24
model_path = "luxiaoguo123/LFmodel-GRPO"

df = pd.read_csv(f"./dataset/{dataset}.csv")
hist_data = np.array(df["Hist"].apply(eval).values.tolist())[:, -hist_len:][0]
pred_data = np.array(df["Pred"].apply(eval).values.tolist())[:, :pred_len][0]
context = df["Text"].values[0]

model = LFTimeSeries(hist_len=hist_len, pred_len=pred_len, model_path=model_path)
out_text = model.predict(hist_data, context)
out = model.predict(hist_data)
```

### 时间序列问答

```python
import numpy as np
import pandas as pd
from model.model import LFTimeSeries

dataset = "TSQA"
model_path = "luxiaoguo123/LFmodel-GRPO"

df = pd.read_csv(f"./dataset/{dataset}.csv")
series = np.array(df["Series"].apply(eval).values.tolist())[0]
question = df["Question"].values[0]
answer = df["Answer"].values[0]

model = LFTimeSeries(model_path=model_path)
out = model.analyze(question, series)

print(f"{out} / {answer}")
```

## 环境要求

```bash
pip install -r requirements.txt
```

主要依赖：
- torch >= 2.5.1
- transformers >= 4.51.3
- peft >= 0.19.1
- unsloth >= 2026.6.9（训练用）
- trl >= 0.18.2（GRPO 训练用）
- bitsandbytes（QLoRA 4bit 量化）
- datasets, scikit-learn, pandas, numpy

硬件：建议 GPU 显存 >= 24GB（如 RTX 4090 / L20X）

## 各阶段核心指标

| 指标 | Pretrain | SFT-V2 | GRPO |
|------|----------|--------|------|
| Parse Rate | 96% | 100% | 92% |
| Valid Token Rate | 34.7% | 94.0% | 8.5% |
| MAE | 0.209 | 0.190 | 0.113 |
| 4-gram 重复率 | 0.095 | 0.000 | 0.099 |
| Distinct-2 | 0.540 | 0.060 | 0.783 |

## 引用

本项目基于 ChatTime 论文修改，如果觉得有用请引用原论文：

```tex
@inproceedings{
  author    = {Chengsen Wang and Qi Qi and Jingyu Wang and Haifeng Sun and Zirui Zhuang and Jinming Wu and Lei Zhang and Jianxin Liao},
  title     = {ChatTime: A Unified Multimodal Time Series Foundation Model Bridging Numerical and Textual Data},
  booktitle = {AAAI Conference on Artificial Intelligence},
  year      = {2025},
}
```

原论文地址：https://arxiv.org/abs/2412.11376
