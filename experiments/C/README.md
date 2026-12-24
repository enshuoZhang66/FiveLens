# 组员 C：对抗鲁棒性与自然退化

对应仓库分工：[`TEAM.md`](../../TEAM.md) 的 C 节，入口 [`lab/robust.py`](../../lab/robust.py)。

## 1. 任务与基准缺口

仓库基准 `runs/classroom` 已包含 KD 学生和 AT 学生的 7 步 PGD 结果，但没有：

1. **同轮数纯干净继续训练对照**。原 `RESULTS.md` 明确指出 AT 多了 4 轮训练，无法区分“额外轮数”和“对抗项”的作用。
2. **20 步 PGD**。默认只测 7 步。
3. **`ε=1/255`**。基准只测 2、4、8/255。

本次 C 实验补上这三项，并保持其余变量不变：

- 初始学生：`runs/classroom/pocket.pt`（KD 学生）；
- 数据划分、教师、随机种子、超参数：直接继承 `runs/classroom`；
- 训练扰动：最大 `4/255`，训练阶段 3 步 PGD；
- 测试：FGSM 与 PGD，预算 `ε=[1,2,4,8]/255`；PGD 分别 7 步和 20 步；
- 干净对照 `CleanFT`：从同一个 KD 学生出发，再做 4 轮、同一优化器、同一批数据、同样使用教师软标签，**只删除对抗项**；
- 训练轮数和初始化：KD 不追加训练；CleanFT 和 AT 都追加 4 轮。

## 2. 代码改动

| 文件 | 改动 | 目的 |
|---|---|---|
| `lab/robust.py` | `harden(..., adversarial=True)` 增加可选干净分支；`clean_control=true` 时训练并保存 `cleanft.pt`；`robust.pt` 增加 `CleanFT` 和 `clean_history`；AT 与 CleanFT 训练前重设为同一随机起点 | 隔离“额外训练轮数”和“对抗训练项” |
| `fork.py` | C 的参数白名单增加 `clean_control` | 用现有 fork 流程生成可复现配置 |
| `shift.py` | `--students-only`；按需延迟导入 `lab.data`；若存在 `cleanft.pt` 则一并评测 | 无 CLIP 权重时也能完成本地学生自然退化对照 |

没有修改 `runs/classroom` 的任何文件，也没有修改教师、提示、适配器和 D 模块。

## 3. 运行命令

```powershell
# 在 FiveLens 根目录执行；Python 3.11.5，torch 2.16.0+cpu，CPU 4 线程
python -m unittest discover -s tests -v

python fork.py C runs/c7_control pgd=7 "eps=[1,2,4,8]" clean_control=true
python run.py C --out runs/c7_control --config runs/c7_control/config.json --threads 4 --device cpu

python fork.py C runs/c20_control pgd=20 "eps=[1,2,4,8]" clean_control=true
python run.py C --out runs/c20_control --config runs/c20_control/config.json --threads 4 --device cpu

python shift.py --out runs/c20_control --students-only
python experiments/C/analyze_c.py
```

测试结果：11 项中 10 项通过，1 项因缺少 CLIP 权重跳过（`test_teacher`）。C 主流程耗时：`c7_control` 92.018 秒，`c20_control` 140.625 秒（均含训练与评测）。

## 4. 主要结果

### 4.1 干净对照与 ε=4/255

288 张已知类测试图，每类 48 张。百分比为测试准确率。

| 模型 | 干净 | FGSM 4/255 | PGD-7 4/255 | PGD-20 4/255 |
|---|---:|---:|---:|---:|
| KD | 68.40 | 14.93 | 8.68 | 7.64 |
| CleanFT | 68.75 | 13.89 | 8.33 | 7.29 |
| AT | 68.40 | 31.60 | 25.35 | 23.96 |

- AT 对 KD 的 PGD-20 增益为 **+16.32 个百分点**，配对 bootstrap 95% 区间 **[12.15, 20.49]**。
- 同轮数 CleanFT 对 KD 的 PGD-20 差异为 **−0.35 个百分点**，区间 **[−2.08, 1.39]**。
- AT 的增益不是“多训练 4 轮”带来的；干净继续训练本身不产生鲁棒性。

### 4.2 分预算 PGD-20

| 模型 | 1/255 | 2/255 | 4/255 | 8/255 |
|---|---:|---:|---:|---:|
| KD | 52.43 | 30.21 | 7.64 | 1.04 |
| CleanFT | 47.57 | 29.17 | 7.29 | 1.04 |
| AT | 54.86 | 44.10 | 23.96 | 4.17 |

AT 在所有预算下都高于 KD，但 8/255 下也只有 4.17%，不能把实验解释成“鲁棒性保证”。

### 4.3 7 步是否足够

同一配置下，7 步相对 20 步的平均差异最大约为 **1.39 个百分点**（AT 在 4/255）：

- 1/255：三种模型的 PGD 差异不超过 0.35 个百分点；
- 2/255：0–1.04 个百分点；
- 4/255：1.04–1.39 个百分点；
- 8/255：差异 0。

结论：**7 步足以复现方法排序和主要结论；要报告更严格的绝对鲁棒性，20 步更保守。**

### 4.4 自然退化

| 模型 | 干净 | 灰度 | 模糊 | 变暗 |
|---|---:|---:|---:|---:|
| KD | 68.40 | 64.24 | 41.32 | 41.67 |
| CleanFT | 68.75 | 64.24 | 41.67 | 35.76 |
| AT | 68.40 | 62.50 | 44.10 | 28.47 |

- 抗 FGSM/PGD 的 AT 在模糊上略好（+2.78），但在变暗上明显更差（−13.19）。
- CleanFT 在变暗上也比 KD 低 5.90，说明部分自然退化差异来自额外训练轮数，而不完全是 4/255 对抗项。
- 对抗鲁棒性不能直接迁移到光照/模糊退化；需要单独做自然退化评测。

### 4.5 失败例

AT 在 PGD-20、4/255 下，CIFAR-10 测试索引 9044（内部行号 59044）：
干净预测为“鸟”，干净置信度 87.26%，抗攻击后预测为“猫”。说明高干净置信度不能替代鲁棒性评估。

## 5. 交付文件

- `metrics.csv`：长表，含每个模型、步数、攻击、预算的准确率、正确数、both、flip rate、linf。
- `steps_compare.csv`：7 步与 20 步的对照。
- `control_compare.csv`：干净、FGSM4、PGD7、PGD20。
- `natural.csv`：自然退化。
- `per_class.csv`：AT 与 KD 的逐类 PGD-4 对比。
- `failure_cases.csv`：AT 干净正确、PGD-4 错误的样本列表（前 20 个）。
- `summary.json`：机器可读汇总和配对区间。
- `fig_*.png`：报告图。
- `table_eps4.md`：可直接复制的表。
- `C_section_for_RESULTS.md`：可直接并入 `RESULTS.md` 第 4 节的课程报告章节。
- `build_reports.py`：重新生成两份 Word 报告。
- `PR_DESCRIPTION.md`：可直接粘贴到 Pull Request 的标题、改动、复现和结果说明。
- `runs/c7_control`、`runs/c20_control`：完整实验输出。

## 6. 边界

- 只测本地 KD/CleanFT/AT 学生；没有重新训练教师，也没有做 CLIP 零样本鲁棒性。
- 288 张已知类测试图，样本量有限；只做一个种子；结论是该配置下的描述性结论，不是总体保证。
- 自然退化只评测本地学生；CLIP 模板、CoOp 的自然退化仍以仓库原有 `shift.csv` 为准。
- 训练扰动固定 4/255，测试只覆盖 FGSM/PGD（L∞ 有界、原始像素域），没有覆盖 AutoAttack、其他范数或自适应攻击。
- 所有原始数据、教师和上游模型来自仓库基准，没有重新下载 CLIP 权重。

## 7. PR 建议

```bash
git switch -c c/robustness
git add lab/robust.py fork.py shift.py experiments/C
git commit -m "补充同轮数干净对照、20步PGD与自然退化对照"
```

PR 描述建议直接引用本 README 的 4.1–4.4 表，并注明没有覆盖 `runs/classroom`。
