## DeepFashion 多模态图像描述

本项目基于 DeepFashion-MultiModal 数据集，仅依赖图像与文本描述信息，提供了可复现的训练/评测脚本，包含以下内容：

- **两类新实现的模型结构**
  - `CNNGRUCaptioner`：ResNet/Vision Transformer 全局表示 + GRU 解码器。
  - `GridAttentionCaptioner`：网格区域特征 + Transformer Encoder 自注意力 + GRU 注意力解码器。
- **两项评测指标**
  - METEOR（基于 NLTK）。
  - ROUGE-L。

### 1. 环境准备

```bash
pip install -e .
```

默认依赖请见 `pyproject.toml`，包含 `torch`, `torchvision`, `nltk`, `tqdm`, `Pillow` 等。

### 2. 数据放置
数据集链接：images.zip
链接: https://pan.baidu.com/s/1AXu0IeUnpQayqmJhOpisDg 提取码: vkd7 
```
E:/111/
  captions.json
  images/
    images/<*.jpg>
```

若目录不同，可在命令行中通过 `--captions` 与 `--images` 参数指定。

### 3. 训练示例

```bash
python main.py --model cnn_gru --epochs 5 --batch-size 16 --limit 2000
python main.py --model grid_attention --epochs 5 --batch-size 8 --limit 1000
```

常用参数：

- `--limit`：调试模式下可限制样本数量。
- `--vocab-path`：词表缓存，默认 `vocab.json`。
- `--output-dir`：模型及指标输出目录，默认 `runs/`。

### 4. 评测

训练结束将自动在验证集、测试集上进行推理，输出 METEOR 与 ROUGE-L。结果记录在 `runs/<model>_metrics.json`。
