# PR: 增加同轮数干净对照、20 步 PGD 与自然退化对照

## 摘要

本 PR 实现组员 C 的鲁棒性实验：

- 增加同轮数的纯干净继续训练对照 `CleanFT`，分离“额外训练轮数”和“对抗项”的影响；
- 将测试预算扩展到 `ε = 1, 2, 4, 8 /255`；
- 同时评测 7 步和 20 步 PGD；
- 保留默认 C 流程的兼容性，新增行为由 `clean_control=true` 显式开启；
- `shift.py` 增加 `--students-only`，无 CLIP 权重时也能评测本地学生自然退化。

## 改动文件

- `lab/robust.py`
  - `harden(..., adversarial=True)` 增加干净分支；
  - `clean_control=true` 时训练、保存 `cleanft.pt`；
  - `robust.pt` 增加 `CleanFT`、`clean_history`；
  - AT 与 CleanFT 训练前重置到同一随机起点。
- `fork.py`
  - C 的参数白名单加入 `clean_control`。
- `shift.py`
  - 增加 `--students-only`；
  - 延迟导入需要 CLIP tokenizer 的 `lab.data`；
  - 存在 `cleanft.pt` 时一并评测。
- `experiments/C/`
  - `README.md`、`C_section_for_RESULTS.md`、`PR_DESCRIPTION.md`
  - 汇总 CSV/JSON、课程报告用图、复现脚本。

## 复现

```powershell
python -m unittest discover -s tests -v

python fork.py C runs/c7_control pgd=7 "eps=[1,2,4,8]" clean_control=true
python run.py C --out runs/c7_control --config runs/c7_control/config.json --threads 4 --device cpu

python fork.py C runs/c20_control pgd=20 "eps=[1,2,4,8]" clean_control=true
python run.py C --out runs/c20_control --config runs/c20_control/config.json --threads 4 --device cpu

python shift.py --out runs/c20_control --students-only
python experiments/C/analyze_c.py
```

`runs/` 已被 `.gitignore` 忽略；本 PR 不提交完整训练输出，仅保留 `experiments/C` 中的汇总结果、图和说明。

## 主要结果

测试集为 288 张已知类图（每类 48 张），种子 42。

| 模型 | 干净 | FGSM 4/255 | PGD-7 4/255 | PGD-20 4/255 |
|---|---:|---:|---:|---:|
| KD | 68.40% | 14.93% | 8.68% | 7.64% |
| CleanFT | 68.75% | 13.89% | 8.33% | 7.29% |
| AT | 68.40% | 31.60% | 25.35% | 23.96% |

- AT 相对 KD 的 PGD-20 增益为 16.32 个百分点（配对 bootstrap 95% 区间 [12.15, 20.49]）；
- CleanFT 相对 KD 为 -0.35 个百分点，说明鲁棒性增益来自对抗项，而不是额外 4 轮训练；
- 7 步与 20 步不改变排序；4/255 下 7 步最多高估 1.39 个百分点；
- 8/255 下 AT 仅 4.17%，变暗条件下 AT 仅 28.47%，不能将结论外推为通用鲁棒性。

## 测试

```text
python -m unittest discover -s tests -v
Ran 11 tests ... OK (skipped=1)
```

跳过项为 `test_teacher`，原因：当前环境没有下载 CLIP 权重。C 主实验只依赖缓存的 `features.pt` 和本地学生，不受影响。

## 边界

- 只评测本地 KD/CleanFT/AT 学生，不重新训练教师，也不评测 CLIP 的零样本鲁棒性；
- 自然退化仅评测本地学生；CLIP 模板与 CoOp 的自然退化仍以既有 `runs/classroom/shift.csv` 为准；
- 单一种子、288 张测试图、训练 4 轮，只测 ℓ∞ 的 FGSM/PGD，不含 AutoAttack、其他范数或自适应攻击。
