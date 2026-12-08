# MD-SRNet 模型实现

MD-SRNet 的五个分支分别对每个试次打分。FBST-DE 和 FBST-LD 采用相同的卷积结构，输入的频带特征不同。TSR-EEGNet、SASF 和 RF-TSP 则从原始波形、统计特征和协方差中学习。我们用 SRCF 融合同一被试内的五组排名，再选出正性试次。

| 模型或步骤 | 方法与代码 |
| --- | --- |
| TSR-EEGNet | [脑电波形分类器](scripts/pretrain_seed_eegnet.py)中的 `eegnet` 定义时空卷积，`ranking_loss_tf` 定义被试内成对排序损失。参赛模型采用随机初始化，排序损失权重为 1。训练脚本也支持可选的 SEED 预训练。 |
| SASF | [特征提取](scripts/extract_direction2_features.py)把波形转换为频谱、不对称性和连接性等特征。[被试内变换](features/subject_centered_features.py)产生中心化值和相对名次，[岭分类器训练](scripts/train_direction2_feature_model.py)选择 `ridge` 和 `subject_enhanced`。 |
| FBST-DE 与 FBST-LD | [滤波组卷积分类器](scripts/train_fbcnet_like.py)中的 `feature_tensor` 构造输入，`FBCNetLike` 学习分频带空间滤波和时间特征。选项 `--feature-kind de` 和 `--feature-kind logbp_de` 分别对应两路输入。 |
| RF-TSP | 用固定收缩估计[各频带的协方差](riemann/filterbank_cov.py)，经[切空间映射](riemann/tangent_features.py)得到特征向量，再用[逻辑回归](riemann/train_riemann_models.py)分类。 |
| SRCF | [被试内排序与融合](fusion/rank_fusion.py)计算相对名次，[Top-4](fusion/top4_metrics.py)完成标签分配。可以查看[融合权重搜索](fusion/search_weights.py)和[应用权重](fusion/apply_rank_fusion.py)两个独立入口。 |

我们还尝试了 [IAG-EEG 自适应图模型](scripts/train_direction3_iag_model.py)，从[静态电极图](scripts/train_direction3_graph_model.py)出发学习跨电极关系。IAG-EEG 仅用于探索，没有参与上表五个分支的最终融合。

## 运行条件

- 从仓库根目录进入 `competition/` 后使用 `python scripts/脚本名.py --help` 或 `python fusion/apply_rank_fusion.py --help` 查看参数。训练脚本默认从 `competition/data/processed/` 读取，参数可以覆盖这些路径。
- 波形分支使用 TensorFlow/Keras，滤波组卷积和自适应图使用 PyTorch。特征处理和传统分类器使用 NumPy、pandas、SciPy、h5py 和 scikit-learn。生成 Excel 时另需 openpyxl。SASF 的岭分类器不依赖可选的 XGBoost、LightGBM。
- 默认波形窗口为 30 导、250 Hz、10 秒。波形脚本读取带 `X` 数据集的 HDF5 格式 MAT，并使用逐窗口的 CSV 元数据对应被试、试次、标签和折号。运行训练前需自行准备有权使用的数据及相应预处理结果。本仓库不含数据准备的完整流水线。部分分支读取的特征文件名带有 `v2` 后缀，使用自备文件时须显式指定特征矩阵和配套的列名文件。

## 在自己的试次分数上运行 SRCF

为每个分支准备一个 CSV，至少包含 `subject_id,trial_id,prob_pos` 三列。同一被试须有 8 个不同试次，五个文件的被试与试次编号必须完全对齐。将下例中的 CSV 文件名换成自己的输入文件，并使 `--prediction` 的次序与[融合权重](../results/stage6_weights.json)中的 `models` 数组一致。

从 `competition/` 运行下列命令。输出中的 `prob_pos` 是融合脚本沿用的列名，rank 模式下保存的是加权百分位秩。`pred_top4` 为最终标签。

```sh
python fusion/apply_rank_fusion.py --weights-file ../results/stage6_weights.json --prediction fbcnet_de=de.csv --prediction fbcnet_logbpde=ld.csv --prediction eegnet_rank_lam1=eegnet.csv --prediction d2_v2=sasf.csv --prediction riemann_fb=riemann.csv --out-file outputs/fused.csv
```

如果只是想观察一个分支分数如何影响第 4 和第 5 名，请运行仓库根目录提供的[合成数据演示](../demo/)。
