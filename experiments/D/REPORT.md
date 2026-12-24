# FiveLens 组员 B：学生侧知识蒸馏实验报告

> 范围：本目录交付的是分工手册中的 **B 模块（教师—学生蒸馏）**。按本次任务要求统一放在 `experiments/D/`，并不表示做了 D 模块的开放世界检测。实验对象是已经训练好的教师、固定的数据划分和学生 `Pocket` 网络；没有改动 `runs/classroom/` 中的已发布基线。

## 1. 结论摘要

1. **先确认了实验环境可靠。** 在 PyTorch 2.6.0+cpu 下重跑默认 B 配置，CE、Hard、KL、KD 四组的 logits、特征和训练历史与仓库已发布学生**逐位一致**，见 [复现校验](reproduction_check.json)。
2. **蒸馏明显优于只用干净支持集的监督学习。** 同一学生仅 210,232 个可训练参数；验证集规则选出的 T=5 全量 KD，干净测试准确率从 CE 的 53.82% 提到 **69.10%**（+15.28 个百分点，配对 bootstrap 95% 区间 +9.72～+20.83）。但相对已发布 Teacher 的 93.40%，仍有 24.31 个百分点的差距，轻量化不是无损压缩。
3. **软标签贡献了大部分蒸馏收益，几何项在这一个训练种子下主要改善校准。** T=3 时，KD 与仅用软标签的 KL 测试准确率同为 68.40%，但 KD 把测试 ECE 从 9.77% 降到 **5.29%**。T=5 时全量 KD 测试准确率 69.10%、ECE 5.72%；KL 是 68.40%、8.82%。T5 的 +0.69 个百分点准确率差并不显著（配对区间 −2.43～+3.82）。
4. **几何项不是“加上就稳定涨点”。** 单独保留 cosine 或 relation 项，在三个温度下的验证准确率都没有超过 KL-only；两项同时保留时才在 T=3/T=5 恢复到验证集最佳。T=1 时，加几何项的测试准确率反而低于 KL（63.19% 对 65.63%，差 −2.43 个点，区间 −6.25～+1.39）。
5. **温度不能太低。** T=1 的全量 KD 验证准确率 63.33%，低于 T=3/T=5 的 65.83%；测试准确率 63.19%，比 T=5 低 5.90 个点（区间 −9.03～−3.13）。T=3 与 T=5 的验证准确率并列，按预先说明的“验证宏 F1 优先”选择 T=5；二者测试差 +0.69 个点不显著，不能宣称 T=5 必然更好。
6. **部署侧收益来自模型变小，不来自蒸馏损失本身。** 四个对照及所有消融学生都是同一架构、同参数量；CPU 4 线程下 T=5 KD 单样本推理中位 0.3925 ms、batch 64 为 7.55 ms（约 8,474 样本/秒）。KD 的训练时间约为 CE 的 2.7 倍，还需要预训练教师提供软目标。

所有准确率/ECE 均为百分数；差分是百分点（pp）。结论只针对固定 classroom 配置、单个训练种子 42 和固定测试集，边界见 §7。

## 2. 研究问题与受控设计

### 2.1 问题拆解

- **RQ1 监督信号：** 学生从教师处获得的收益，是只用支持标签、额外无标注输入、输出软分布，还是特征与关系几何监督带来的？
- **RQ2 温度：** 温度 $T\in\{1,3,5\}$ 如何改变 KL/KD 的验证曲线、选中轮次、准确率与校准？
- **RQ3 几何项：** 在余弦特征对齐和批内关系对齐中，单独去掉一项会怎样？
- **RQ4 代价：** 参数量、训练开销和实际推理延迟是多少？

### 2.2 固定变量

- 数据：复用 `runs/classroom/features.pt`；CIFAR-10 像素、预计算教师 logits/特征和划分均固定。支持集/验证集/测试集/蒸馏池分别为每类 16 / 20 / 48 个样本、池共 240 个无标签样本；测试共 288 张。Tiny 学生只看 32×32 像素，不使用教师特征作为输入。
- 教师：`runs/classroom/teacher.pt` 的已训练组合 Teacher（含已发布 prompt/adapter 分支）。B 阶段教师冻结，不反传教师。
- 学生：`lab.distill.Pocket`，三层 Conv–BN–SiLU–MaxPool + 线性投影 + 固定锚点余弦分类头；总可训练参数 **210,232**。同一个 run 的四个 arm 都用 `seed(42+313)` 重建同一初始化、AdamW(lr=0.003, weight_decay=0.005)、CosineAnnealingLR、24 epochs、有标签 batch 24、蒸馏池 batch 64（最后一批 48）及同一增强。四组参数量相同。
- 选步：每个 arm 每轮在 120 张 **clean validation** 上评估，取严格更大的最早验证准确率对应权重；测试集不参与选步或超参数选择。最终测试评估在验证规则确定温度/配置后进行。

### 2.3 四个对照

| arm | 训练输入 | 损失（除特别注明外均训练 24 epochs） |
|---|---|---|
| CE | 仅 24 张有标签支持图/步 | 监督交叉熵 |
| Hard | 24 张支持图 + 同一批池图 | 支持标签 CE + 池图对教师 argmax 硬伪标签 CE |
| KL | 同 Hard | 支持标签 CE + $0.5\,T^2\mathrm{KL}(\mathrm{softmax}(z_s/T)\|\mathrm{softmax}(z_t/T))$，作用于拼接后的整批 logits |
| KD（默认） | 同 Hard | KL 项 + $3\cos$ 特征对齐 + $2\,MSE$ 批内关系矩阵对齐；几何项同样作用于整批 |

因此 **Hard 与 KD 不是严格的单变量对照**：它们既不同损失也使用了不同梯度路径/权重。本报告把 CE→Hard/KL/KD 的差异解释为完整训练配方差异，不把全部差距单独归因于某一个损失项。几何消融才固定了 KD 框架与权重，只改两项系数。

### 2.4 温度与消融矩阵

9 个独立训练 run，每个 run 内训练四个 arm，共 36 个学生模型；其中用于温度/几何结论的 KD 类模型为完整因子设计：

| 温度 | KD-family 的几何系数（cosine, relation） | 来源 |
|---|---|---|
| T=1, 3, 5 | (0, 0) 等价于只用 KL 软分布 | 对应温度全量 run 的 KL arm |
| T=1, 3, 5 | (3, 0) 仅 cosine 特征方向对齐 | `t*_cosine_only` run 的 KD arm |
| T=1, 3, 5 | (0, 2) 仅 relation 批内关系对齐 | `t*_relation_only` run 的 KD arm |
| T=1, 3, 5 | (3, 2) 完整 KD | `t*_full` run 的 KD arm |

CE/Hard 不含温度，在每个 run 中作为同种子重复对照，验证了它们的输出一致。完整设置与超参数见 [registry.json](registry.json) 和 [configs/](configs/)；所有配置只改动 `temperature`、`kd_cosine_weight`、`kd_relation_weight`，其他配置与基线相同。

### 2.5 指标与不确定性

- 报告干净验证/测试的 Top-1 准确率、六类宏 F1、ECE（10 个等宽置信度箱的加权 |confidence−accuracy|，越低越好）。ECE 衡量校准而非区分能力，且 288 个测试样本下的小差异应谨慎解读。
- 单个准确率给 Wilson 95% 区间，它描述**固定模型在评估样本上的抽样不确定性**，不是跨训练种子的方差。
- 配对比较沿用仓库 `lab.metrics.paired`：同一测试样本上模型 A/B 的对错差，3000 次配对 bootstrap 百分位区间（seed 42），是条件于当前训练结果的区间，不是 95% 保证。未做多重比较校正；区间跨 0 的均不宣称为确定涨点。

## 3. 环境与基线复现

本次本地运行：Windows、CPU、PyTorch 2.6.0+cpu、NumPy 2.5.4、Python 3.13.7；训练及最终延迟测试 `torch.num_threads=4`，batch/增强/学习率/轮数与仓库一致。GPU 未用于本次实验，因此不报告 GPU 延迟。仓库发布基线 manifest 记录的是 Python 3.10.11 / PyTorch 2.5.1+cpu。

`t3_full` 对应的新运行是本地 `runs/D_repro`。虽然环境版本不同，**四组 CE/Hard/KL/KD 的 logits、特征、逐轮 history 均与原发布 `runs/classroom/student.pt` 逐位相同**，配置相同，详细机读见 [reproduction_check.json](reproduction_check.json)。这既验证了本次默认代码向后兼容，也降低了硬件调度差异对准确率的疑虑。训练墙钟时间不同（例如发布记录 B 阶段总 72.3 s，本次复现 61.302 s），所以运行速度只比较本次同一机器同一协议的测量，不与旧日志横比。

## 4. 实验结果

### 4.1 四种训练信号对照（T=3，默认完整 KD）

| arm | 验证 Acc | 验证宏 F1 | 验证 ECE | 测试 Acc | 测试宏 F1 | 测试 ECE | 选中轮 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CE | 53.33 | 53.04 | 30.51 | 53.82 | 53.65 | 31.05 | 15 |
| Hard | 64.17 | 63.93 | 16.64 | 67.01 | 67.10 | 13.10 | 20 |
| KL | 65.00 | 64.80 | 13.89 | 68.40 | 68.18 | 9.77 | 19 |
| KD | 65.83 | 65.63 | 9.47 | 68.40 | 68.23 | 5.29 | 19 |

![四种蒸馏对照](figures/distillation_controls.png)

- CE→Hard 的测试提升约 13.19 个点，说明**把蒸馏池图像用作额外软/硬信号输入**本身非常关键；仅这个截图不能把 CE→Hard 归因于“教师知识”，因为输入数量、更新次数也同时变了。
- Hard→KL 的测试准确率再提高 1.39 个点，验证提高 0.83 个点；点估计方向与软标签比硬标签传递更多类间信息一致，但样本量小。
- 同温度 KL→KD 的准确率点估计仅 +0.83 个验证点、测试持平，而测试 ECE 从 9.77% 明显降到 5.29%，宏 F1 从 68.18% 小升到 68.23%。因此本项目数据支持“几何项改善置信度校准/可能改善边界排序”，不支持“几何项稳定大幅提高准确率”。
- 与 T=5 KD 相比：KD 相对 CE 测试 +15.28 pp，配对 95% 区间 [+9.72,+20.83]；相对 Hard +2.08 pp（−1.74～+6.25）；相对 KL +0.69 pp（−2.43～+3.82）。后两者区间均跨 0，只能报告方向性证据。完整配对结果含验证/测试共 66 条，见 [paired_comparisons.csv](paired_comparisons.csv)。

### 4.2 温度扫描：T=1 明显欠佳，T=3 与 T=5 在验证集并列

完整 KD（cosine=3, relation=2）：

| T | 验证 Acc | 验证宏 F1 | 验证 ECE | 测试 Acc | 测试宏 F1 | 测试 ECE | 选中轮 | 训练秒 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 63.33 | 63.21 | 5.96 | 63.19 | 62.98 | 4.94 | 20 | 14.91 |
| 3 | 65.83 | 65.63 | 9.47 | 68.40 | 68.23 | 5.29 | 19 | 14.60 |
| 5 | **65.83** | **66.01** | 10.58 | **69.10** | **69.08** | 5.72 | 19 | 14.08 |

![KD 验证曲线](figures/kd_validation_by_temperature.png)

- **选择规则（只用验证集）：** 先最大化验证准确率；准确率并列时比较验证宏 F1；仍并列时温度更低者优先。T=3 与 T=5 都命中 79/120=65.83%。T=5 的验证宏 F1 66.01% 高于 T=3 的 65.63%，因此把 **T=5 的完整 KD** 作为后续推荐的本地操作点；若只用验证准确率，无法区分两者。
- T=1 的测试准确率比 T=3 低 5.21 pp，配对区间 [−8.33,−2.43]；比 T=5 低 5.90 pp，区间 [−9.03,−3.13]。验证集上 T=1 相对 T3/T5 点估计低 2.50 pp，但小区间跨 0；测试集的配对证据更清楚。低温度使软目标更尖锐、软化不足，且这里固定了强几何权重；不能简单说“温度越高越好”，因为验证 ECE 反而 T=1 最低、T=5 最高。
- T=3 与 T=5 的测试差 +0.69 pp，配对区间 [−1.74,+3.13]（这是条件于单一训练种子的结果）。T=5 在本次验证/测试点估计、宏 F1 较好，但相对 T=3 的优势不足以声称稳定优越；保留两者为合理温度区间更诚实。
- KL 的温度行为见 [temperature_controls.csv](temperature_controls.csv)：T=1 的 KL 测试 65.63%、T=3/T=5 68.40%；变化方向与 KD 对 T=1 的敏感性一致。训练曲线显示 T=1 KD 在后期增长弱于另外两者，同时 T=1 的测试 ECE 最低，体现准确率与校准的权衡。

![来源：逐轮验证准确率](figures/kd_validation_by_temperature.png)

> 曲线图来源为 `histories.csv` 的逐轮 clean validation accuracy；每条线每个点对应一轮，无平滑、未用测试集挑点。

### 4.3 几何项消融：准确率与校准结论不同

下列每个温度内，“None”是只用 KL 软分布的对照；各 KD-family 训练使用同样的初始化、epoch、数据与温度。完整数据见 [geometry_ablation.csv](geometry_ablation.csv)。

| T | 几何项 | 轮 | 验证 Acc | 验证 F1 | 验证 ECE | 测试 Acc | 测试 F1 | 测试 ECE |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | None（KL-only） | 19 | 65.00 | 65.02 | 12.83 | 65.63 | 65.40 | 10.13 |
| 1 | cosine only | 21 | 61.67 | 61.56 | 15.71 | 64.24 | 64.16 | 4.60 |
| 1 | relation only | 16 | 60.00 | 59.34 | 13.19 | 61.46 | 60.99 | 9.76 |
| 1 | both（KD） | 20 | 63.33 | 63.21 | 5.96 | 63.19 | 62.98 | 4.94 |
| 3 | None（KL-only） | 19 | 65.00 | 64.80 | 13.89 | 68.40 | 68.18 | 9.77 |
| 3 | cosine only | 21 | 64.17 | 64.13 | 12.06 | 67.71 | 67.56 | 7.40 |
| 3 | relation only | 18 | 65.83 | 65.35 | 10.12 | 67.71 | 67.16 | 8.16 |
| 3 | both（KD） | 19 | 65.83 | 65.63 | 9.47 | 68.40 | 68.23 | 5.29 |
| 5 | None（KL-only） | 20 | 65.00 | 64.97 | 14.03 | 68.40 | 68.39 | 8.82 |
| 5 | cosine only | 18 | 62.50 | 62.04 | 10.27 | 68.75 | 68.55 | 6.02 |
| 5 | relation only | 19 | 63.33 | 63.22 | 9.45 | 69.10 | 69.03 | 5.95 |
| 5 | both（KD） | 19 | **65.83** | **66.01** | 10.58 | **69.10** | **69.08** | **5.72** |

![T=5 几何项消融](figures/geometry_ablation.png)

**准确率角度**

- 单开 cosine 或单开 relation 在 T=1/3/5 的验证准确率都低于各自 None（差 −0.83～−5.00 pp 不等，区间多数跨 0）；单独几何监督没有显示出可靠的准确率增益。
- T=3：both 的验证 65.83% 略高于 None 的 65.00%（+0.83 pp；配对验证区间 [−5.00,+6.67]），测试持平 68.40%。相对 cosine-only/relation-only 的测试差各约 +0.69 pp，区间跨 0。both 的验证宏 F1 65.63% 高于 relation-only 的65.35% 和 cosine-only的64.13%，点估计支持两项兼顾而非单开。
- T=5：both 验证 65.83% 高于 None 的65.00%（+0.83 pp，区间 [−3.33,+5.00]）；测试 both 69.10% 比 None 68.40% 高 +0.69 pp（[−2.43,+3.82]）；相对 cosine_only +0.35 pp（[−1.74,+2.43]）；相对 relation_only 准确率相同（[−3.13,+3.13]）。但单开者的验证准确率明显下降（cos 62.50、rel 63.33），both 才恢复验证选择。
- T=1：both 测试63.19%，比 None 65.63%低2.43 pp（[−6.25,+1.39]）；relation_only 比 None低4.17 pp（[−7.99,−0.35]），是该组唯一配对区间不跨0的几何准确率下降。方向提示：**低温下叠加较强几何约束可能过约束**，不是任何温度都涨点；T=1 结果也解释为什么不能只报 T=5。

**校准角度**

- T=3 最清楚：KL-only ECE 9.77%，仅 cosine 7.40%，仅 relation 8.16%，both **5.29%**（比 KL 降4.49 pp；测试准确率却相同）。单开任一项都降 ECE，但都没有两项合用低；在这套固定权重下二者对校准有互补性。验证 ECE 也从 KL13.89% 降到 both9.47%。
- T=5：KL-only 8.82%，cos-only6.02%，rel-only5.95%，both5.72%；two项合用 ECE 点估计最低，但差距较小。
- T=1：KL-only10.13%，cos-only4.60%，both4.94%，relation-only9.76%。cosine 项似乎主导了低温时的校准收益，但此时准确率下降，不能只凭低 ECE 推荐 T=1。
- 因而最稳妥的结论是：**软标签/额外池图主要驱动准确率提升；余弦和关系正则的明显收益体现在置信度校准，尤其 T=3；二者对准确率的边际收益不确定。** ECE 的小样本波动和未多重比较校正的限制同样适用于这些比较。

### 4.4 错误分析：轻量学生的剩余误差在哪里

对验证选出的 T=5 完整 KD（测试 199/288 正确，89 个错误），逐样本记录见 [errors.csv](errors.csv)，矩阵行=真实、列=预测、顺序为飞机/汽车/鸟/猫/狗/卡车：

```
[[43,  0,  2,  2,  1,  0],   飞机
 [ 4, 33,  2,  1,  0,  8],   汽车
 [ 3,  0, 27, 11,  6,  1],   鸟
 [ 0,  2, 10,  28,  7,  1],   猫
 [ 2,  0,  5, 11, 30,  0],   狗
 [ 2,  6,  0,  1,  1, 38]]   卡车
```

- 错误最多的具体方向：bird→cat 11、dog→cat 11、cat→bird 10、automobile→truck 8、cat→dog 7、bird→dog 6、truck→automobile 6、dog→bird 5、automobile→airplane 4、bird→airplane 3。前三个方向已经覆盖32/89个错误。
- 其中猫、狗、鸟三类之间的细粒度动物互混共50/89个错误（56.2%）；汽车↔卡车14个、汽车↔航空器等形状/背景混淆也可见。错误集中于相似形状、纹理与颜色，符合仅64×64感受野瓶颈的小网络限制，但这里没有做细粒度解释实验，不能断定原因。
- 与固定的已发布 Teacher（269/288正确，93.40%）配对：两者都正确191、学生对学生错8、教师对学生错78、两者都错11。学生89个错误中有78个是教师能正确分类的。因此教师确有可学习的剩余信号，但仅靠当前软目标/几何损失没有全部迁移；差距也未必能完全归因于模型容量或蒸馏方法，需要进一步控制实验。

### 4.5 效率：参数量、训练时间与推理延迟

**参数量与训练成本。** 四个 arm 和全部几何消融的学生都是 `Pocket` 同一结构，210,232个可训练参数；差异只在训练信号和最终权重，部署时都是同一个学生网络。本机 CPU 4线程纯训练墙钟秒数（不含 fork/数据读取，来自各 student.pt 的实际记录，9个run范围）：

| arm | 训练时间范围（s/run） | 说明 |
|---|---:|---|
| CE | 4.97～5.87 | 每步只看24张有标签图像 |
| Hard | 13.92～14.52 | 每步额外处理池图、前向学生/教师软目标 |
| KL | 14.08～15.34 | 同上，附加软分布KL |
| KD | 13.99～15.38 | 同上，附加几何损失 |

本实验设置下 KD-family 训练约比 CE 多花 2.7～2.8 倍时间；但 Hard/KL/KD彼此差别小于计时噪声，不可据此断言几何项有额外可测训练成本。蒸馏还依赖已训练教师、其 logits/特征存储（基线 `teacher.pt`/`features.pt`）和额外池图，部署时学生不再需要教师前向。训练时间是本机单次测得、共享CPU环境可能有抖动，不是严谨硬件基准。

**推理延迟（[runtime.csv](runtime.csv)，真实保存的权重重新加载测量）。** 每个权重在 eval 模式、CPU 4线程、输入已归一化32×32浮点张量，只计一次 `net(x)` 前向；不含 PNG解码、缩放、量化或上游CLIP/教师调用。每个 batch 预热20次；batch1测300次、batch64测120次，报中位数与P10/P90。

| 代表权重 | 参数量 | batch 1 中位 ms | batch 64 中位 ms | batch 64 吞吐（样本/秒） |
|---|---:|---:|---:|---:|
| T=3 完整 KD（复现基线） | 210,232 | 0.3811 | 7.4904 | 8,544 |
| T=5 完整 KD（验证选择） | 210,232 | 0.3925 | 7.5528 | 8,474 |

- 9个完整 KD 权重的范围：batch1中位 0.3473～0.4040 ms；batch64中位 7.2469～7.9484 ms，对应 8,052～8,831 样本/秒。T=5 KD 的 batch1 P10/P90约0.3767/0.6498 ms；batch64 P10/P90约6.7487/8.5367 ms；波动主要来自CPU调度/缓存。
- T=3的 CE/Hard/KL/KD 四个同结构权重 batch1中位分别0.3480/0.3568/0.3852/0.3811 ms，batch64分别7.9633/7.9512/7.9080/7.4904 ms；差异约在测量噪声量级，**没有任何算法从代数上减少部署计算量**。T=5 KD相对 T=3 KD的延迟差别也不是速度改进。
- 轻量化的收益是学生只需210,232参数、前向为小卷积网络；代价是准确率由Teacher的93.40%降到69.10%，且训练需要额外监督。本次未测GPU、内存峰值、能耗或手机端延迟，不能把CPU数字外推为手机端实时性结论。

### 4.6 本地推理入口自检

为验证训练产物能接到仓库的推理封装，导出缓存中的一个真实测试图像（test_index=0，CIFAR行号50489，真实标签飞机），用本地 `runs/D_t5` 的 `pocket.pt` 和已发布基线未改动的 `gate.pt` 临时拼接后运行 `predict.py --model KD --rule MCM`。返回 route=KD、closed_class=飞机、edge_confidence=0.930645；MCM分数0.187638超过借用阈值0.175022，decision=飞机，预测正确。证据见 [inference_check.json](inference_check.json)。

这只是一次**接口冒烟测试**，不是独立外部图像精度评估；阈值来自基线而非为 T=5 重新校准。若组长决定把默认部署学生升级为 T=5 KD，应在新的独立 run 目录重算 C/D（鲁棒、拒识阈值、报告），不能把旧阈值结果当新学生的性能。本次没有修改默认 `pocket.pt` 或已发布下游结果。

## 5. 代码改动及可复现性

### 5.1 最小向后兼容改动

- `lab/distill.py`：新增 `geometry_weights(config)`，读取可选键 `kd_cosine_weight`（缺省3.0）、`kd_relation_weight`（缺省2.0），要求非负数值；`fit` 以这两个权重乘 cosine/relation 损失。缺省行为与原式 `3*cosine+2*relation` 等价，已用新 CPU 环境逐位复现四 arm 验证。`run()` 仍保存四 arm 的 `student.pt` 以及 KD 的默认 `pocket.pt`，下游 B/C/D 接口不变。
- `fork.py`：允许 B 角色覆盖上述两个几何权重；温度/epochs等原有参数保留。
- `tests/test_lab.py`：新增 `test_geometry_weights` 检查默认值、关闭单/双项、非法负数/布尔/字符串报错。
- `.gitignore`：忽略本地 `.deps/` 与 `_wheels/`，防止环境大文件误提交。
- `experiments/D/`：本报告、分析脚本、注册表、配置、机器可读汇总/图/错误清单；**不包含权重、原始图像集、教师缓存或本地运行环境**。

### 5.2 从已发布 classroom 基线重放

以下命令在仓库根、按 README 配好 Python/PyTorch 后执行；`runs/` 是本地输出目录，不应提交。`fork.py` 从原 `runs/classroom` 复制上游教师/特征等只读输入，不改原目录。

```bash
# 默认 T=3 复现（本报告中的 t3_full / D_repro）
python fork.py B runs/D_repro
python run.py B --config runs/D_repro/config.json --out runs/D_repro --threads 4 --device cpu

# 温度扫描：T=1、T=5（T=3 见上）
python fork.py B runs/D_t1 temperature=1
python run.py B --config runs/D_t1/config.json --out runs/D_t1 --threads 4 --device cpu
python fork.py B runs/D_t5 temperature=5
python run.py B --config runs/D_t5/config.json --out runs/D_t5 --threads 4 --device cpu

# T=1/3/5 的几何消融：仅 cosine 或仅 relation
python fork.py B runs/D_t1_cos_only temperature=1 kd_cosine_weight=3 kd_relation_weight=0
python run.py B --config runs/D_t1_cos_only/config.json --out runs/D_t1_cos_only --threads 4 --device cpu
python fork.py B runs/D_t1_rel_only temperature=1 kd_cosine_weight=0 kd_relation_weight=2
python run.py B --config runs/D_t1_rel_only/config.json --out runs/D_t1_rel_only --threads 4 --device cpu
python fork.py B runs/D_t3_cos_only temperature=3 kd_cosine_weight=3 kd_relation_weight=0
python run.py B --config runs/D_t3_cos_only/config.json --out runs/D_t3_cos_only --threads 4 --device cpu
python fork.py B runs/D_t3_rel_only temperature=3 kd_cosine_weight=0 kd_relation_weight=2
python run.py B --config runs/D_t3_rel_only/config.json --out runs/D_t3_rel_only --threads 4 --device cpu
python fork.py B runs/D_t5_cos_only temperature=5 kd_cosine_weight=3 kd_relation_weight=0
python run.py B --config runs/D_t5_cos_only/config.json --out runs/D_t5_cos_only --threads 4 --device cpu
python fork.py B runs/D_t5_rel_only temperature=5 kd_cosine_weight=0 kd_relation_weight=2
python run.py B --config runs/D_t5_rel_only/config.json --out runs/D_t5_rel_only --threads 4 --device cpu
```

`experiments/D/configs/*.json` 是九组设置的独立快照（为显式性起见全量组也写出了默认权重3.0/2.0）；`fork.py` 创建的实际 run config 对全量组省略缺省键，数值语义相同，分析脚本用缺省值核对。每 run 应在新目录顺序运行，模型训练是CPU确定性的，但精确浮点复现依赖同版本/线程/硬件，避免同时跑多个训练以防墙钟时间干扰。

```bash
# 从本地 runs 读取九组结果，写 metrics.csv、histories.csv、几何/温度表、配对统计、errors.csv、summary.json、reproduction_check.json 和三张图
python experiments/D/analyze_distill.py --runs runs

# 无并发训练时测保存的KD学生延迟，写 runtime.csv（并把已有 runtime.csv 纳入 summary.json）
python experiments/D/benchmark_runtime.py --runs runs --threads 4
python experiments/D/analyze_distill.py --runs runs

# 回归测试（本次12项，1项因不含完整CLIP教师权重而按设计skip）
python -m unittest discover -s tests -v
```

本次 Windows 受限环境通过仓库根设置 `$env:PYTHONPATH=(Join-Path (Get-Location).Path '.deps')` 加载手动解包的CPU轮子；这只是本地环境细节，`.deps/` 已被忽略且没有提交。独立推理自检的本地图片导出/复制与 predict 命令见 §4.6 和 [inference_check.json](inference_check.json)。

## 6. 交付文件索引

| 文件 | 内容 |
|---|---|
| [REPORT.md](REPORT.md) | 本报告：问题、设计、结果、错误分析、局限、复现步骤 |
| [summary.json](summary.json) | 机器可读汇总：协议、环境、全表、选中配置、配对 CI、混淆矩阵、运行时间 |
| [metrics.csv](metrics.csv) | 36个实际训练 arm 的参数量、选中轮、验证/测试 Acc/F1/ECE、Wilson区间、训练秒、记录延迟 |
| [temperature_controls.csv](temperature_controls.csv) | T=1/3/5 的完整四对照表（CE/Hard/KL/KD） |
| [geometry_ablation.csv](geometry_ablation.csv) | 3温度×4几何配置，含与同温度KL-only的差 |
| [histories.csv](histories.csv) | 36个arm逐轮训练损失与 clean 验证准确率，共864行 |
| [paired_comparisons.csv](paired_comparisons.csv) | 66条配对准确率差与bootstrap区间，含验证与测试 |
| [errors.csv](errors.csv) | 选中 T=5 KD 的89个测试错误：CIFAR行号、真实/预测类、置信度、教师是否也错 |
| [runtime.csv](runtime.csv) | 实际保存权重的CPU推理延迟：9个KD权重、T=3四arms，batch1/batch64 |
| [reproduction_check.json](reproduction_check.json) | 新跑默认配置与已发布基线逐位一致性的证据 |
| [inference_check.json](inference_check.json) | T=5 pocket 的本地 predict.py 冒烟测试记录 |
| [registry.json](registry.json)、[configs/](configs/) | 九组实验的变体、权重与完整配置 |
| [analyze_distill.py](analyze_distill.py)、[benchmark_runtime.py](benchmark_runtime.py) | 汇总/绘图/误差分析与延迟基准脚本 |
| [figures/](figures/) | 验证温度曲线、T=5几何消融条形图、T=3四臂对照条形图 |

原始学生权重/教师缓存仍在本地被忽略的 `runs/`，没有上传仓库；上传评审的是小型表格、图、配置、代码与本报告。

## 7. 边界、失败风险与后续建议

1. **单种子。** 所有训练用种子42；没有多种子重复，因而不能估计训练随机性方差。配对bootstrap区间只说明当前固定模型下测试样本的不确定性，不能把“KD T5−T3=+0.69pp”外推到新的初始化。建议下一步至少补3个训练种子，报告均值±标准差；若均值增益仍小，应优先把结论写成校准收益而非准确率提升。
2. **样本量小。** 验证120张，一张=0.833pp；测试288张，一张=0.347pp。T3/T5验证准确率并列，T5仅凭验证宏F1微小差被选，选择本身有不确定性。T=3作为保守备选同样合理；若队长优先简单稳定，保留默认T=3更兼容已发布下游。
3. **几何权重未调。** 沿用基线(3,2)不保证最优。在T=1这种欠佳温度，强正则与较低温度可能冲突；单独几何项不如KL准确，可能因固定权重太大或训练预算小，不能说明relation/cosine本质上无用。可进一步做几何权重较小值、warm-up/退火、损失梯度范数或特征相似度诊断；不要仅根据本次测试集反向挑超参。
4. **校准度量的局限。** ECE只反映10箱平均置信度差距，不能代表OOD、鲁棒性或所有部署可靠性；没有做ECE跨种子区间、NLL/Brier或可靠性图置信带，因此“几何项改善校准”是本次数据上的点估计模式，需后续多种子/更多校准指标复核。预测准确率不显著提升的结论同样不能等同于“无收益”，只能说点估计和条件区间不足以证明稳定提升。
5. **适用数据范围。** 只跑了 classroom 的已缓存特征/Tiny 32×32学生；没有重新训练教师、没有重新比prompt/adapter等上游，也没有验证 extended 配置或真实大模型API。下游 robust/reject/report 没有用T=5重算；本报告没有宣称最终端到端系统指标已更新。
6. **性能数字范围。** 未测GPU/内存/能耗/真实手机延迟，CPU延迟是单机4线程小模型基准，运行时间含系统调度抖动。相对Teacher的参数压缩比没有在本次实验重新核验Teacher全部可训练/固定参数，不应引用未经核对的数字；只报告已验证学生210,232参数和相对基线准确率差。

**一句话总结：** 在 FiveLens 的固定小样本课堂上，教师软信号（尤其配合温度>1）明显把可部署的小学生从欠拟合的纯监督基线拉起来；余弦/关系几何损失的价值主要体现在把置信度校准得更好，而非在本实验的单一训练种子下稳定抬高Top-1。采用T=5作为本次验证选出的操作点，把T=3当保守备选，是对现有证据更诚实的使用方式。
