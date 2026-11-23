# 双视图协同序列推荐实验

`llmesr_dual_view` 使用 LLM 编码的物品语义向量作为共享 Adapter 的输入。目标用户从行为和语义空间分别检索近邻，近邻历史可压缩为 SASRec 前缀。最后一个有效历史物品位置的输出用于下一项 BCE、候选排序与单跳近邻 MSE。I2I CF loss 用训练共现图的边监督 Adapter 输出的物品向量，Fusion 门控控制用户样本的权重。

## 1. 准备环境和数据

在仓库根目录使用独立的 Python 3.11 或 3.12 环境，并安装与服务器 CUDA 环境匹配的 PyTorch。新模型的依赖在 `data/requirements_dual_view.txt`。

```bash
python -m pip install -r data/requirements_dual_view.txt
DATASET=fashion
DATA_DIR="data/$DATASET/handled"
GPU=0
```

准备以下文件。用户和物品 ID 为正整数，物品 ID 0 用于 padding。

| 文件 | 格式 |
| --- | --- |
| `inter_timed.txt` | 每行 `user_id item_id unix_timestamp`，空格或 Tab 分隔 |
| `id_map.json` | `id2item` 将下游 Item ID 映射到原始物品 ID |
| `item2attributes.json` | 按原始物品 ID 索引的元数据，默认编码 `title description categories` |

有原始数据时，在 `data/` 下运行 `python data_process.py --dataset fashion` 可生成带时间戳的交互文件和映射。已有数据可直接导出同样格式。保留原始时间戳，目标同一时间戳的事件也会被排除在该样本的历史之外。默认使用 leave-two-out，训练共现边仅使用截止预测时点已发生的训练交互。测试近邻可使用该时点已发生的验证交互。

## 2. 生成特征并运行完整模型

```bash
# 1. 冻结 Qwen，只训练 Item ID 表
python -m data.prepare_dual_view warmup --data-dir "$DATA_DIR" \
  --device "cuda:$GPU" --batch-size 4 --epochs 3 --seed 42

# 2. 导出语义物品表、两路用户向量和近邻
python -m data.prepare_dual_view export --data-dir "$DATA_DIR" \
  --device "cuda:$GPU" --max-len 50 --behavior-k 10 --semantic-k 10

# 3. 训练下游模型，保存最佳检查点并评估测试集
bash experiments/dual_view.bash "$DATASET" --gpu_id "$GPU" \
  --train_batch_size 64 --seed 42 --log --check_path full_s42

# 复评或导出最终用户向量
bash experiments/dual_view.bash "$DATASET" --gpu_id "$GPU" --check_path full_s42 --do_test
bash experiments/dual_view.bash "$DATASET" --gpu_id "$GPU" --check_path full_s42 --do_emb
```

默认产物是 `$DATA_DIR/dual_view_warmup.pt` 和 `$DATA_DIR/dual_view_features.pt`。检查点在 `saved/<dataset>/llmesr_dual_view/<check_path>/pytorch_model.bin`，`--do_emb` 在同目录写出 `dual_view_user_embeddings.pt`，包含用户 ID、预测时点和向量。评估、续训和向量导出需要同一份特征文件和匹配的模型尺寸、上下文参数。使用自定义导出路径时，下游通过 `--dual_view_artifact PATH` 指定文件。续训可以用 `--keepon --keepon_path full_s42 --check_path continued_s42`。

## 3. 在同一份特征上做消融

以下各行都在前缀命令后追加参数，例如运行仅 BCE 的对照。

```bash
bash experiments/dual_view.bash "$DATASET" --gpu_id "$GPU" \
  --train_batch_size 64 --seed 42 --log --check_path bce_only_s42 \
  --lambda_cf 0 --lambda_consistency 0 --dual_view_context none
```

| 实验 | 相对完整模型追加的参数 | 可比较的贡献 |
| --- | --- | --- |
| 仅 BCE | `--lambda_cf 0 --lambda_consistency 0 --dual_view_context none` | 同一语义 Item Adapter 和因果 SASRec 的内部对照 |
| BCE + I2I | `--lambda_consistency 0 --dual_view_context none --disable_cf_gate` | 与仅 BCE 比较图监督 |
| BCE + I2I + 门控 | `--lambda_consistency 0 --dual_view_context none` | 与上一行比较用户门控 |
| I2I 等权边 | `--cf_edge_weight uniform` | 保留按共现强度选正对，消融边权对 loss 的影响 |
| I2I 原始计数 | `--cf_edge_weight count` | 与默认 `log_count` 比较边权尺度 |
| 门控只读行为或语义 | `--cf_gate_view behavior` 或 `--cf_gate_view semantic` | 固定近邻和物品表示，只消融 Fusion 输入 |
| 仅协同前缀 | `--lambda_cf 0 --lambda_consistency 0` | 与仅 BCE 比较近邻历史的前缀作用 |
| 仅一致性 | `--lambda_cf 0 --dual_view_context none` | 与仅 BCE 比较近邻 MSE |
| 前缀只用一路 | `--dual_view_context behavior` 或 `--dual_view_context semantic` | 固定一致性近邻，切换前缀使用的视图 |
| 完整模型去掉单个组件 | `--lambda_cf 0`、`--disable_cf_gate`、`--dual_view_context none` 或 `--lambda_consistency 0` | 每次只改一个参数，测量该组件在完整模型中的贡献 |
| 近邻侧停止梯度 | `--detach_neighbors` | 对比两侧回传与仅目标用户侧回传 |
| 协同 token 数量 | `--collab_token_num 1`、`2` 或 `4` | 固定检索结果，改变压缩后的上下文长度 |

`--dual_view_context` 只控制 SASRec 前缀来源。一致性仍使用特征文件内两路近邻去重后的并集。`--cf_gate_view` 只控制用户门控输入。三类实验可分别切换近邻本身、前缀来源和门控视图。

## 4. 重导出特征的实验

**切换检索视图或 K**时，复用同一份预训练检查点，每组结果保存在单独文件中。可以对比 `10/0`、`0/10` 和 `5/5`，先固定近邻总预算，再记录去重后实际近邻数。

```bash
python -m data.prepare_dual_view export --data-dir "$DATA_DIR" \
  --device "cuda:$GPU" --behavior-k 10 --semantic-k 0 \
  --artifact "$DATA_DIR/dual_view_behavior_only.pt"

bash experiments/dual_view.bash "$DATASET" --gpu_id "$GPU" \
  --train_batch_size 64 --seed 42 --log --check_path behavior_only_s42 \
  --dual_view_artifact "$DATA_DIR/dual_view_behavior_only.pt"
```

**衡量 Item ID NTP 的作用**时，固定 Qwen revision、初始化种子和下游配置，用 `--epochs 0` 导出随机初始化的 ID 表，再与预训练后的 ID 表对比。两次分别导出特征。语义 Item 向量在相同 Qwen、文本和元数据配置下来自同一编码流程。

```bash
python -m data.prepare_dual_view warmup --data-dir "$DATA_DIR" \
  --device "cuda:$GPU" --epochs 0 --seed 42 \
  --checkpoint "$DATA_DIR/dual_view_id_init.pt"

python -m data.prepare_dual_view export --data-dir "$DATA_DIR" \
  --device "cuda:$GPU" --checkpoint "$DATA_DIR/dual_view_id_init.pt" \
  --artifact "$DATA_DIR/dual_view_id_init_features.pt"
```

修改 `--item-fields` 或 `--semantic-max-tokens` 也需要重导出。字段配置同时影响物品语义向量和语义用户检索。若只想比较物品文本配置，可关闭协同前缀和一致性，并关闭 CF 门控，让语义检索结果不参与下游训练。

## 5. 常用参数

| 位置 | 参数和默认值 | 配置方法 |
| --- | --- | --- |
| NTP | `--model Qwen/Qwen3-Embedding-4B`、`--revision`、`--id-capacity 50000` | 对比实验固定模型版本，容量需覆盖映射后的实际目录。NTP 对实际物品类别计算损失。 |
| NTP 资源 | `--batch-size 4`、`--logit-chunk-size 128`、`--gradient-checkpointing` 默认开启 | 显存受限时先降低 batch 或 logit chunk，chunk 不改变 full-catalog 交叉熵。 |
| 特征导出 | `--max-len 50`、`--aug` 默认关闭，`--semantic-max-tokens 512` | 下游使用对应的 `--max_len` 和 `--aug`。预训练和导出的 `--max-len` 是各自阶段的输入长度。 |
| SASRec | `--hidden_size 64`、`--num_heads 1`、`--trm_num 2`、`--collab_token_num 2` | `hidden_size` 需能被 `num_heads` 整除。基础前缀配置可用 `--dual_view_context both`。 |
| 损失权重 | `--lambda_cf 0.1`、`--lambda_consistency 0.1` | 设为 0 可关闭对应损失，推荐 BCE 始终启用。 |
| I2I 采样 | `--cf_max_pairs 32`、`--cf_positives_per_item 4`、`--cf_negatives 16`、`--cf_temperature 0.2` | 先固定正负采样，再比较边权或门控。无有效物品对的样本跳过 CF。 |
| 门控 | `--fusion_dim 64`、`--cf_gate_reduction normalized` | 默认除以门控权重和。用 `mean` 测试绝对衰减，可配 `--cf_gate_target 0.5`、`--cf_gate_penalty 1.0`。 |
| 评估 | `--train_neg 1`、`--test_neg 100`、`--eval_seed 42` | 保持评估种子和负样本数一致。同一用户和预测时点在消融实验中会得到相同的评估候选。小目录可统一降低 `--test_neg`。 |

## 6. 对比和记录

- 主表用相同数据、历史长度、评估候选和训练预算运行，例如下游随机种子 `42 43 44`。每个配置和种子用独立的 `--check_path`。报告 HR@10、NDCG@10 的均值和标准差，记录有效近邻数、CF 物品对数及门控分布。开 `--log` 可保留独立的 TensorBoard 运行目录。
- 仓库旧 proposal 和 SASRec 可分别通过 `bash experiments/efficient_compress.bash fashion` 与 `python train_baseline.py --model_name sasrec --dataset fashion` 运行，它们使用各自的预处理产物和数据加载器。若要用这些结果做严格可比的表格，先对齐样本切分、时间边界、候选集合和训练预算。仅 BCE 行适合直接衡量本实现各组件的贡献。 [旧 proposal 说明](README_efficient_compress.md)
