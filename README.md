# FiveLens 开放集图像分拣实验

**A 模块实测**　[同等参数下的 Adapter、LoRA 与 Tip 对照](experiments/A/README.md) · [离线交互页](experiments/A/index.html) · [配置](experiments/A/config.json) · [结果表](experiments/A/results)

[五人分工](TEAM.md) · [协作与提交](CONTRIBUTING.md) · [基准实验记录](RESULTS.md) · [论文和代码来源](SOURCES.md) · [复现说明](REPRODUCE.md)

## 组员从这里开始

仓库包含一套跑通的基准实验。每位组员从自己的 Fork 开发，在独立目录重新训练或评测，再发起 Pull Request，写明改动和实验依据。无需等其他人先完成。

| 负责人 | 代码入口 | 建议完成的首个实验 |
|---|---|---|
| 组长 | [连续提示学习](lab/prompt.py) | 比较 4、16、32 步，检查灰度和模糊图上的变化 |
| A | [视觉适配](lab/adapt.py) | 固定 10,240 个参数，比较 LoRA 与 Adapter，并加入 Tip 对照 |
| B | [学生蒸馏](lab/distill.py) | 改变温度，单独关闭特征损失和关系损失 |
| C | [鲁棒性](lab/robust.py) | 增加同轮数的干净训练对照，比较不同扰动预算 |
| D | [开放集拒识](lab/reject.py) | 比较三种校准目标，评估未知误收与教师复核成本 |

先看 [六类分类指标](runs/classroom/metrics.csv)、[开放集指标](runs/classroom/open_set.csv) 和 [端侧路由结果](runs/classroom/cascade.csv)。下载后在本地打开 `runs/classroom/index.html` 即可交互查看。GitHub 文件预览不执行页面脚本。

```bash
git clone https://github.com/enshuoZhang66/FiveLens.git
cd FiveLens
```

**研究问题**　每个类别只能标注 16 张图时，怎样把 CLIP 的少样本迁移能力交给一个小型图像分类器？当输入变模糊、像素受到扰动或类别超出训练范围时，哪些预测还能自动通过？

项目用真实的 OpenAI CLIP ViT-B/32、CIFAR-10 和 PyTorch 完成训练、蒸馏、评估与单图推理。主实验的 6 个已知类为飞机、汽车、鸟、猫、狗、卡车。鹿、青蛙、马、船只在未知类测试中出现。这里“未知”指本次下游训练未使用这些类别，CLIP 预训练可能见过它们。

## 马上开始

1. 先打开 [交互实验结果](runs/classroom/index.html)。整个文件可离线使用。按图片查看预测，切换方法查看混淆矩阵，调节拒识阈值，观察误收的未知图片。页面读取预先计算的结果，调阈值不会修改权重。
2. 读 [五人分工与合并](TEAM.md) 和 [实测报告](RESULTS.md)。后者列出失败案例、控制变量和结论边界。
3. Windows 下建议解压到短路径，如 D 盘的 FiveLens 文件夹。安装带 py 启动器的 64 位 Python 3.10。双击 01_setup.cmd 建立项目内虚拟环境并运行测试。仅首次安装依赖需要网络。用 05_local_app.cmd 打开本地单图预测窗口，可切换普通蒸馏、对抗微调、三类拒识规则。也可把 JPG 或 PNG 拖到 04_predict.cmd。
4. 双击 02_experiment.cmd 在 runs/replay 重跑主实验、少样本重复抽样和自然退化实验。中断后重启可复用主流程中已完成的阶段。重复抽样与退化实验会从头计算。03_open_results.cmd 始终打开交付时的基准结果。
5. GitHub 仓库保留复现实验所需的基准缓存和学生模型。训练新提示、重提特征、运行完整实验或需要教师推理时，在项目根目录运行 python run.py fetch，从官方来源下载约 524 MB 到 assets 并校验完整性。已有资源时会先校验再复用。

## 手动运行

在项目根目录打开 PowerShell。所有示例中的 python 指向项目虚拟环境。也可以使用下列显式路径避免环境冲突。

```powershell
py -3.10 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py run.py fetch
& $py -m unittest discover -s tests -v
& $py run.py all --config configs/smoke.json --out runs/smoke
& $py run.py all --out runs/replay --resume
& $py sweep.py --out runs/replay
& $py shift.py --out runs/replay
& $py run.py report --out runs/replay
& $py predict.py runs/classroom/examples/489.png --model AT --rule MCM
& $py predict.py runs/classroom/examples/489.png --cascade 0.25
```

Linux 和 macOS 可使用 python3.10 -m venv .venv 后激活 .venv/bin/activate。下载器调用系统 curl。实际验证环境为 Windows、Python 3.10.11、CPU、PyTorch 2.5.1。requirements-tested.txt 是该环境的已安装版本快照。使用其他平台可能有数值和速度差异。运行 CUDA 需另装与显卡匹配的 PyTorch，再给 run.py、sweep.py、shift.py 传 --device cuda。本项目只验证了 CPU 路径。

## 实验规模与运行约束

| 配置 | 每类训练标签 | 每个已知类的蒸馏池 | 每类测试 | 用途 |
|---|---:|---:|---:|---|
| configs/smoke.json | 2 | 8 | 3 | 验证流程，结果没有统计意义 |
| configs/classroom.json | 16 | 240 | 48 | 已跑完并保存在 runs/classroom |
| configs/extended.json | 16 | 700 | 200 | 扩大评估，需单独运行 |

建议先使用完整配置复现，再把研究假设写进分工表。扩展实验用 python run.py all --config configs/extended.json --out runs/extended。每个新的配置使用独立输出目录。调整显存或内存可降低 batch，它控制 CLIP 提取批大小。不同阶段读取 manifest.json 的配置，配置变动会阻止混用。--resume 仅根据文件和完成记录跳过阶段，不识别代码变更。改代码后请在复制出的新目录里显式重跑相应阶段，接着用 all --resume 重算下游。重跑主干后请重新生成 sweep 和 shift 两个独立实验，避免引用旧文件。

## 工程结构和接口

| 命令或文件 | 任务 | 结果 |
|---|---|---|
| run.py prepare | 分层取样、编码、记录原始行号 | features.pt |
| run.py lead | 4 个手写模板、集成、训练共享 CoOp 上下文 | prompt.pt |
| run.py A | Adapter、末端投影 LoRA、Tip 缓存及超参搜索 | adapt.pt |
| run.py merge | 验证集选支路及权重 | teacher.pt |
| run.py B | 四种学生监督信号，同等更新预算 | student.pt、pocket.pt |
| run.py C | 局部扰动、对抗微调、样本记录 | robust.pt、hardened.pt |
| run.py D | MCM、MSP、负词证据比较，独立校准 | reject.pt、gate.pt |
| run.py report | 统计区间、端侧路由、错误追踪、离线界面 | index.html、results.json 和 CSV |
| sweep.py | 4 个样本量、3 个随机种子、7 种输出 | sweep.csv、sweep.json |
| shift.py | 4 种图像条件、8 个模型或模板 | shift.csv |
| predict.py、gui.py | 单张图片推理、判定或拒识 | 命令行 JSON 或本地窗口 |
| fork.py、combine.py | 新建组员实验、合并组长与 A | 独立配置和阶段记录 |

各单步命令都可加 --out runs/replay。未指定时默认写入 runs/classroom，请优先用 fork.py 或显式新目录，保存原结果。

所有主实验文件按 features.pt 的全局行号对齐。x 是 uint8 的 N×3×32×32，z 为投影前 N×768 特征，w 为 768×512 投影权重，f 为归一化视觉特征，texts 为 4×6×512。split 保存 support、val、cal、pool、test、ood 的下标。rows 中训练集沿用 0 至 49999，测试集加 50000。pool 的 y 已设为 −1。teacher.pt 中 logits 为按方法索引的 N×6 分类得分，features 为 N×512，anchors 为 6×512。KD 和 AT 权重包含固定文本原型，单独部署学生只需对应权重与 gate.pt。仅加载可信项目权重。

## 结果文件怎么读

- metrics.csv 包含验证准确率、已知类测试准确率、宏 F1、ECE 和训练参数量。Teacher 是组合，参数量列留空。
- samples.csv 逐图记录官方测试索引、真值、各模型强制分类结果和拒识分数。未知输入的强制分类没有“答对”的可能，请结合阈值判断。
- robustness.csv 的 acc 为扰动后准确率，both 为干净与扰动均正确的比例，drop 为原本正确的样本中被翻转的比例，linf 为实际最大绝对像素变化。
- open_set.csv 中 ID 是 ROC 的正类。coverage 对应已知接收率，false_accept 为未知误收率，correct_accept 为已知总体中的正确接收比例，accepted_acc 的分母为已接收的已知样本。
- cascade.csv 比较学生直答与教师复核。stress_gate.csv 将扰动和拒识联测。详细训练历史、混淆矩阵、ROC 点和自助法区间保存在 results.json。
- sweep.csv、shift.csv 是独立补充实验。扩展时请明确验证、校准、测试用途，避免依据测试集挑参。

源码与数据来源见 [参考实现与边界](SOURCES.md)。
