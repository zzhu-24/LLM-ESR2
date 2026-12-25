# 双视图协同序列推荐实验

`llmesr_dual_view` 将物品语义向量与双视角用户融合向量共同输入共享 Adapter。目标用户从行为和语义空间分别检索近邻，近邻历史可压缩为 SASRec 前缀。最后一个有效历史物品位置的输出用于下一项 BCE、候选排序与单跳近邻 MSE。I2I CF loss 用训练共现图的边监督 Adapter 输出的物品向量，Fusion 门控控制用户样本的权重。

**用户条件与特征版本**

- 由行为向量 b、语义向量 s 组成 [b ⊙ s, b, s]，经线性层得到 256 维 f。共享 Adapter 将 [物品语义向量, f] 从 2816 维映射为 128 维。代码将同一权重矩阵按输入分块计算，避免物化批量负样本的拼接张量。
- 目标用户的历史、打分候选及物品对比学习的正负样本都使用目标用户的 f。近邻记忆及一致性分支使用对应近邻在同一预测时点的 f。单视角门控只改变生成 g 的输入。关闭协同监督后，推荐损失仍训练融合层。
- 版本 2 的特征按历史快照保存两路向量，训练、验证和测试共用相同接口。旧版本特征缺少验证和测试向量，需复用行为预训练检查点重新执行 export。旧版下游权重输入维度不同，请使用新路径重新训练下游模型，保留原有检查点及结果。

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
# 1. Freeze Qwen and train the Item ID table.
python -m data.prepare_dual_view warmup --data-dir "$DATA_DIR" \
  --device "cuda:$GPU" --batch-size 4 --epochs 3 --seed 42

# 2. Export semantic items, user views and neighbors.
python -m data.prepare_dual_view export --data-dir "$DATA_DIR" \
  --device "cuda:$GPU" --max-len 50 --behavior-k 5 --semantic-k 5

# 3. Train, save and evaluate the best checkpoint.
bash experiments/dual_view.bash "$DATASET" --gpu_id "$GPU" \
  --train_batch_size 256 --seed 42 --log --check_path full_s42

# Evaluate or export user embeddings.
bash experiments/dual_view.bash "$DATASET" --gpu_id "$GPU" --check_path full_s42 --do_test
bash experiments/dual_view.bash "$DATASET" --gpu_id "$GPU" --check_path full_s42 --do_emb
```

默认产物是 `$DATA_DIR/dual_view_warmup.pt` 和 `$DATA_DIR/dual_view_features.pt`。检查点在 `saved/<dataset>/llmesr_dual_view/<check_path>/pytorch_model.bin`，`--do_emb` 在同目录写出 `dual_view_user_embeddings.pt`，包含用户 ID、预测时点和向量。评估、续训和向量导出需要同一份特征文件和匹配的模型尺寸、上下文参数。使用自定义导出路径时，下游通过 `--dual_view_artifact PATH` 指定文件。续训可以用 `--keepon --keepon_path full_s42 --check_path continued_s42`。

从旧版迁移时请重新导出版本 2 特征，默认每个视角检索 5 名近邻。复评旧版下游检查点时，请使用产生该检查点的代码版本和原始特征。


### 行为提示词与语义分隔符

行为预训练使用以下两段文本。前缀和后缀分别分词，物品 ID 直接查表，每个物品占一个位置。两段文本均不加聊天角色或额外的 BOS。

| 位置 | 参数 | 默认文本 |
| --- | --- | --- |
| 物品序列前 | `--behavior-prompt` | `Find behavioral correlations from the customer's interaction sequence:` |
| 物品序列后 | `--behavior-suffix` | `Conclude the customer's interest.` |

按 Qwen3-Embedding-4B 分词器计算，默认前缀占 10 个位置，后缀占 7 个位置。

- `warmup` 的窗口至多包含 100 次交互。输入前 99 个物品，标签向后移动一位，最长为 10 + 99 + 7 = 116 个位置。启用 `--ntp-eos` 时末尾再加一个 EOS。仅物品位置计算下一物品损失，因果注意力下后缀不影响前面物品的预测。
- `export` 从检查点读取前后缀，保留最近 50 个物品，在后缀之后追加 EOS，并在该位置读取行为用户向量。最长为 10 + 50 + 7 + 1 = 68 个位置。自定义提示词时按实际分词长度计数。
- 单个物品的文本字段之间使用单个换行。语义用户历史按时间顺序拼接最近至多 50 件物品的文本，相邻物品默认以空行（`\n\n`）分隔。论文图中的 `[SEP]` 表示物品边界。单个物品和拼接后的用户历史均保留全部词元，批内按最长输入补齐。
- 导出日志分别报告单个物品和用户历史的最长输入。默认模型 [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) 标注的上下文长度为 32K。超过该长度时程序会发出警告并继续编码，分词器不会自动截断。长文本可能使显存不足，可先将导出批大小降至 `--batch-size 1`。

**复现实验。** 新提示词需要重新运行 `warmup` 和 `export`，再使用新特征训练下游模型。为保留旧实验，请为新的 `--checkpoint`、`--artifact` 和 `--check_path` 指定独立路径，并让下游 `--dual_view_artifact` 指向新特征。旧检查点缺少后缀时按空后缀读取。只修改物品间分隔符时，可复用行为预训练检查点，从 `export` 开始重新生成特征。若需复现使用字面文本 `[SEP]` 的实验，在 `export` 时指定 `--semantic-separator '[SEP]'`。若需复现早期无提示词的模板，在 `warmup` 时指定 `--behavior-prompt "" --behavior-suffix ""`。

## 3. 在同一份特征上做消融

默认模式 `--cf_edge_weight semantic_ratio` 仅使用预测时刻之前的训练交互，对同一用户的不同物品按交互位置对计数。令 `c_i` 为物品出现次数，`c_ij` 为共现次数，`cos_ij` 为冻结文本向量的余弦相似度。对已有边计算

```text
A_col[i,j] = c_ij / ((c_i + eps) * (c_j + eps)) ** rho
A_beh      = RowNorm(A_col / (max(0, cos_ij) + eps))
```

其中 `rho=0.5`、`eps=1e-8`。全图最大值作为公共缩放因子在行归一化时抵消。每行先归一化再筛选正对，重复的无向边保留较大的方向权重。每个用户的 InfoNCE 按有效正对的边权之和归一化，然后按用户门控加权。旧版三种边权选项沿用原来的按用户计数、正对筛选和损失聚合方式。

以下各行都在前缀命令后追加参数，例如运行仅 BCE 的对照。

```bash
bash experiments/dual_view.bash "$DATASET" --gpu_id "$GPU" \
  --train_batch_size 256 --seed 42 --log --check_path bce_only_s42 \
  --lambda_cf 0 --lambda_consistency 0 --dual_view_context none
```

| 实验 | 相对完整模型追加的参数 | 可比较的贡献 |
| --- | --- | --- |
| 仅 BCE | `--lambda_cf 0 --lambda_consistency 0 --dual_view_context none` | 同一语义 Item Adapter 和因果 SASRec 的内部对照 |
| BCE + I2I | `--lambda_consistency 0 --dual_view_context none --disable_cf_gate` | 与仅 BCE 比较图监督 |
| BCE + I2I + 门控 | `--lambda_consistency 0 --dual_view_context none` | 与上一行比较用户门控 |
| I2I 等权边 | `--cf_edge_weight uniform` | 旧版共现采样，正对等权 |
| I2I 原始计数 | `--cf_edge_weight count` | 按旧版共现计数加权 |
| I2I 对数计数 | `--cf_edge_weight log_count` | 复用原对数共现边权 |
| 门控只读行为或语义 | `--cf_gate_view behavior` 或 `--cf_gate_view semantic` | 固定近邻和物品表示，只消融门控分支的输入 |
| 仅协同前缀 | `--lambda_cf 0 --lambda_consistency 0` | 与仅 BCE 比较近邻历史的前缀作用 |
| 仅一致性 | `--lambda_cf 0 --dual_view_context none` | 与仅 BCE 比较近邻 MSE |
| 前缀只用一路 | `--dual_view_context behavior` 或 `--dual_view_context semantic` | 固定一致性近邻，切换前缀使用的视图 |
| 完整模型去掉单个组件 | `--lambda_cf 0`、`--disable_cf_gate`、`--dual_view_context none` 或 `--lambda_consistency 0` | 每次只改一个参数，测量该组件在完整模型中的贡献 |
| 近邻侧恢复梯度 | `--no-detach_neighbors` | 默认仅目标用户侧回传，关闭后两侧均回传 |
| 协同 token 数量 | `--collab_token_num 1`、`2` 或 `4` | 固定检索结果，改变压缩后的上下文长度 |

前缀对两路近邻取并集并去重。一致性约束分别计算两个视角的 MSE，重叠近邻编码一次并分别计入两个视角。切换 `--dual_view_context none` 时，共享模块的默认学习率会切换为 1e-3。若只消融前缀，请显式固定 `--lr`。`--cf_gate_view` 只控制用户门控输入。三类实验可分别切换近邻本身、前缀来源和门控视图。

## 4. 重导出特征的实验

**切换检索视图或 K**时，复用同一份预训练检查点，每组结果保存在单独文件中。可以对比 `10/0`、`0/10` 和 `5/5`，先固定近邻总预算，再记录去重后实际近邻数。

```bash
python -m data.prepare_dual_view export --data-dir "$DATA_DIR" \
  --device "cuda:$GPU" --behavior-k 10 --semantic-k 0 \
  --artifact "$DATA_DIR/dual_view_behavior_only.pt"

bash experiments/dual_view.bash "$DATASET" --gpu_id "$GPU" \
  --train_batch_size 256 --seed 42 --log --check_path behavior_only_s42 \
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

移除原有的 512 词元截断或修改 `--item-fields` 后，需要重新运行 `export`。行为预训练检查点可以复用。字段配置同时影响物品语义向量和语义用户检索。关闭协同前缀、一致性和 CF 门控后，语义用户向量仍参与物品适配。

## 5. 常用参数

| 位置 | 参数和默认值 | 配置方法 |
| --- | --- | --- |
| 行为预训练 | `--model Qwen/Qwen3-Embedding-4B`、`--max-len 100` | `--id-capacity` 默认取 50000 和实际目录大小的较大者。 |
| 预训练 AdamW | `--lr 1e-4`、`--weight-decay 0.01`、`--batch-size 4`、`--grad-accum-steps 8` | 等效批量 32，按实际转移数归一化，最后不足 8 批也更新。 |
| 特征导出 | `--max-len 50`、`--behavior-k 5`、`--semantic-k 5` | 导出和下游训练的最大历史物品数和 `--aug` 要匹配。 |
| SASRec | `--hidden_size 128`、`--num_heads 4`、`--trm_num 2`、`--ffn_size 512`、`--dropout_rate 0.2` | 主序列最大长度 50，前缀单独计数。 |
| 协同上下文 | `--neighbor_max_len 20`、`--collab_layers 2`、`--collab_token_num 2` | 近邻保留最近 20 条交互，交叉注意力与主干均为 4 头。 |
| 下游 AdamW | `--train_batch_size 256`、`--l2 1e-4`、`--context_lr 1e-3` | 共享参数的 `--lr` 默认有前缀时为 2e-4，无前缀时为 1e-3。 |
| 损失权重 | `--lambda_cf 0.1`、`--lambda_consistency 0.01` | 两路各 0.01，可分别用 `--lambda_behavior` 和 `--lambda_semantic` 覆盖。 |
| I2I | `--cf_rho 0.5`、`--cf_max_pairs 16`、`--cf_negatives 64`、`--cf_temperature 0.1` | 默认按调整后的边权选择最多 16 对，负样本从物品目录采样，排除自身和已知共现物品。 |
| 门控 | `--fusion_dim 256`、`--cf_gate_reduction normalized` | 默认按有效用户门控权重之和归一化。 |
| 推荐采样 | `--train_neg 5`、`--test_neg 100`、`--eval_seed 42` | 评估候选按用户及预测时点固定。 |
| 分组阈值 | Beauty-2014 7/6、Fashion 3/2、Games 12/13、Musical 8/9 | 依次为 `--ts_user`、`--ts_item`，其余数据集沿用 10/20。 |

## 6. 对比和记录

- 主表用相同数据、历史长度、评估候选和训练预算运行，例如下游随机种子 `42 43 44`。每个配置和种子用独立的 `--check_path`。报告 HR@10、NDCG@10 的均值和标准差，记录有效近邻数、CF 物品对数及门控分布。开 `--log` 可保留独立的 TensorBoard 运行目录。
- 仓库旧 proposal 和 SASRec 可分别通过 `bash experiments/efficient_compress.bash fashion` 与 `python train_baseline.py --model_name sasrec --dataset fashion` 运行，它们使用各自的预处理产物和数据加载器。若要用这些结果做严格可比的表格，先对齐样本切分、时间边界、候选集合和训练预算。仅 BCE 行适合直接衡量本实现各组件的贡献。 [旧 proposal 说明](README_efficient_compress.md)
