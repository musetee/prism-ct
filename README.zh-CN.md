<h1 align="center">
  <a name="prism-ct" href="https://musetee.org/playgrounds/prism-ct/"><img src="docs/assets/prism_ct_hero.png" width="100%" alt="PRISM-CT：模拟一次扫描，评价重建结果。打开交互演示"></a>
</h1>

<p align="center">
  <a href="https://musetee.org/playgrounds/prism-ct/">交互演示</a> · <a href="https://musetee.org/playgrounds/prism-ct/physics.html">物理实验室</a> · <a href="https://musetee.org/playgrounds/prism-ct/reconstruction.html">重建对比</a><br>
  <a href="README.md"><strong>English</strong></a> ·
  <a href="README.zh-CN.md"><strong>简体中文</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-364651.svg?labelColor=25282a" alt="许可证：Apache-2.0"></a>
  <img src="https://img.shields.io/badge/Python-%3E%3D3.10-364651.svg?labelColor=25282a" alt="Python 3.10 或更高版本">
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-CPU_tests-364651.svg?labelColor=25282a" alt="CPU 测试"></a>
  <a href="studies/lesion_detectability/README.md"><img src="https://img.shields.io/badge/Study-Data_%26_code-364651.svg?labelColor=25282a" alt="研究数据与代码"></a>
</p>

**一种 CT 重建方法更容易检出病灶时，到底是什么变好了？** PRISM-CT 对数字头部模体做宽锥角螺旋扫描仿真，用四种方法重建，再区分两种解释：病灶更清楚，还是背景更稳定。

[看结果](#背景更稳定病灶并没有更清楚) · [看适用范围](#这种提升什么时候会消失) · [运行检查](#快速开始) · [取数据](studies/lesion_detectability/README.md)

> **交互演示用途：** 上方主图与[在线交互演示](https://musetee.org/playgrounds/prism-ct/)用于直观演示 CT 成像几何、能谱硬化与圆周 FDK 重建，**不是**下文宽锥角螺旋病灶研究的数据证据；下文全部数字均来自[已发布的研究数据](studies/lesion_detectability/results)。

## 背景更稳定，病灶并没有更清楚

下面两种方法重建的是同一次扫描。病灶周围的脑组织本应灰度均匀。加权滤波反投影（WFBP）在这里留下一片暗区，频率分离混合方法（FS-Hybrid）基本消除了它。减去无病灶的图像后，两种方法留下的病灶信号几乎相同。

![无病灶与有 6 mm 病灶的头部切片。WFBP 在病灶位置有暗区，FS-Hybrid 没有。两者的病灶信号几乎相同。](docs/assets/example_slices.png)

示例：一次无噪声的 70 keV 扫描，起始角 0°。这是一个极端例子：在全部 48 个位置与角度组合中，WFBP 的背景在这里最暗。

### 这对检出有什么影响？

三种模型观察者在五个数据集上共评估了 5,888 次含噪声扫描（23,552 次三维重建，110,592 个观察者分数，对应已发布的 36,864 条打分记录）。主要任务是检出直径 6 mm、比周围高 10 HU 的病灶，覆盖后颅窝的六个位置和八个球管起始角。

| Closed-Dome 头模，6 mm，+10 HU | WFBP | FS-Hybrid |
|:--|--:|--:|
| 各位置和角度的背景误差范围 | 50.1 HU | **5.6 HU** |
| 重建出的病灶对比度（真值 9.21 HU） | 8.72 HU | 8.77 HU |
| AUC，合并全部位置和角度 | 0.701 | **0.995** |
| 可检测性 *d*′，合并全部位置和角度 | 0.67 | **3.59** |
| AUC，相同位置和角度 | 1.000 | 0.999 |
| 可检测性 *d*′，相同位置和角度 | **5.90** | 4.69 |

合并后，AUC 提高了 +0.293（95% 置信区间 0.291 至 0.296，按舍入前数值计算）。固定位置和起始角后，顺序反了过来：层内平均 AUC 为 1.000 对 0.999（差值 −0.0008，95% 置信区间 −0.0016 至 −0.0002），*d*′ 从 5.90 降至 4.69，因为 FS-Hybrid 的低频噪声更强。

![各位置和起始角的背景误差，以及 WFBP 与 FS-Hybrid 合并和匹配后的可检测性。](docs/assets/study_mechanism.png)

(a) 每个点代表一个起始角，120 kVp，已做骨硬化校正，无噪声。(b) 左侧把所有位置和角度放在一起比较，右侧只在相同位置和角度内比较。

### 怎么确认是背景的作用？

只把 WFBP 的背景偏移换成 FS-Hybrid 的背景偏移，病灶信号和噪声都不变，合并 AUC 就从 0.701 升到 0.999。单是背景这一项就足以解释这次提升。

## 这种提升什么时候会消失？

这取决于观察者、锥角和病灶对比度。如果观察者用固定的脑组织灰度作参照（NPW），提升很大。如果观察者就近估计背景（中心与周边对比，CS）或抑制低频（NPWE），提升会消失，甚至反转。锥角较小时，提升只剩 +0.002 和 +0.004；提高病灶对比度也会明显缩小差距（S0、S2 处 6 mm 病灶从 +10 HU 升至 +20 HU 时，差值由 +0.263 降至 +0.096；将直径增至 14 mm 的影响小得多）。

![四种条件下三种观察者的合并 AUC 差值，FS-Hybrid 减 WFBP。](docs/assets/study_conditions.png)

FS-Hybrid 减 WFBP 的合并 AUC 及 95% 置信区间。主要数据有六个位置，其余各行有两个。只看相同的两个位置时，宽锥角的差值是 +0.267。

**这项研究没有证明什么**

- **只有仿真。** 研究使用两个数字头模，没有患者、人工阅片或商用扫描仪数据，也没有模拟散射、运动和焦点尺寸。
- **这是有意设计的压力测试。** 宽锥角和螺距 1.0 用来产生较强的伪影。在测试的三种螺距中，WFBP 在 1.0 时误差最大。
- **置信区间只反映噪声。** 结果只适用于这些解剖结构、位置和角度，没有做多重比较校正。
- **FS-Hybrid 也有伪影。** Exact 1-PI 会在 FORBILD 头模的均匀组织中留下一个小的假暗点，FS-Hybrid 继承了其中一部分。
- **第二个头模的位置不同。** FORBILD 的病灶位于眼眶附近的颅底，不在后颅窝。

## 研究怎么做

1. **定义解剖结构。** Closed-Dome 是主要头模，[FORBILD 头模](https://www.dkfz.de/en/x-ray-imaging-and-computed-tomography/head-phantom)用来检查另一种解剖结构。
2. **模拟扫描。** 射线以双精度穿过连续几何体，因此没有任何重建方法与仿真共用体素网格。主要扫描条件是 320 排、半锥角 9.17°、螺距 1.0 和 120 kVp 能谱。
3. **用同一组投影做四种重建。** 包括 WFBP、层厚匹配的 WFBP、Exact 1-PI（Katsevich）和 FS-Hybrid。FS-Hybrid 的低频取自 Exact 1-PI，高频取自 WFBP。
4. **打分并拆开原因。** 三种模型观察者给每张图像打分。先比较合并与匹配后的结果，再分别交换平均图像、噪声和背景偏移，找出提升来自哪里。

## 快速开始

需要 Python 3.10 或更高版本，不需要 GPU 或患者数据。

```bash
git clone --recurse-submodules https://github.com/musetee/prism-ct.git
cd prism-ct
python -m pip install -e ".[dev]"
python scripts/fetch_forbild.py
bash scripts/smoke_repro.sh
```

`fetch_forbild.py` 从固定提交下载 FORBILD 定义，并核对 SHA-256。原始来源没有写明许可证，所以本仓库不附带该文件。缺少它时，FORBILD 相关测试会跳过。

## 复现数字

| 检查内容 | 命令 | 4 核 CPU 用时 |
|:--|:--|:--|
| 核对 159 项报告数字与发布结果 | `bash scripts/reproduce_study.sh values` | 几秒 |
| 从 36,864 条观察者打分重算全部 22 份统计表与 JSON | `bash scripts/reproduce_study.sh statistics` | 约 2 分钟 |
| 从模体到 16 项背景误差，完整走一次无噪声 70 keV 扫描 | `bash scripts/reproduce_study.sh scan` | 约 4 分钟 |
| 重绘 README 数据图（`study_mechanism.png`、`study_conditions.png`） | `python scripts/plot_study_figures.py` | 几秒 |

**复现范围说明**

- **仅需 CPU（本仓库可直接跑完）：** 核对全部 159 项报告数值；从已发布的 36,864 条打分记录重算全部 22 份统计表与 bootstrap 置信区间；端到端重跑一次无噪声 70 keV 扫描与 4 种重建并比对 16 项 GPU 存档背景误差（4 位置 × 4 方法，容差 0.02 HU）；重绘两张 README 数据图（`example_slices.png` 亦可在 CPU 约 10 分钟通过 `python -m forward_recon.example_slices` 加 `--slices` 重绘）；运行全部 CPU 单元测试。
- **需要 CUDA GPU 与 `diffct >= 2.5.4`：** 从零重跑全部 5,888 次含噪声 120 kVp 扫描的解析前向投影、两步骨硬化校正与 23,552 次 FP32（关闭 TF32）三维重建，以及早期几何基准中的迭代方法（CGLS、PWLS-Huber）。
- **未随仓库分发（仅提供聚合数值或按需下载）：** 原始三维重建图像缓存（体量过大未入 Git，因此 `mechanism_*.csv` 可核对报告值但无缓存时无法重算）；WFBP 参数扫描原脚本与 GPL 许可的 FreeCT\_wFBP 适配代码（仅收录对照结果值）；无许可证的 FORBILD 模体文件（通过 `scripts/fetch_forbild.py` 按固定提交与 SHA-256 按需下载）。

完整数据清单、随机种子与 GPU 运行命令见[研究说明](studies/lesion_detectability/README.md)（英文）。

## 早期的几何基准

本仓库最初用来比较重建误差，还包括圆周扫描和迭代方法。相关代码和结果仍然保留，并有[单独说明](docs/geometry-benchmark.md)（英文）。它回答的是另一个问题，不能用来支持上面的病灶检出结果。

## 引用与许可

作者信息见 [CITATION.cff](CITATION.cff)。代码采用 [Apache 2.0](LICENSE) 许可证，第三方组件见 [NOTICE](NOTICE)。
