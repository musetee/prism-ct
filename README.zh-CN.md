# PRISM-CT

**PRISM-CT 是一个开源评估框架，用来研究 CT 扫描和重建方式如何影响低对比度病灶的检出。** 它模拟有病灶和无病灶的头颅螺旋 CT 扫描，用四种方法分别重建同一组投影，再用模型观察者评估两类图像有多容易区分。

[English](README.md) · [仿真器](#ct-仿真器) · [交互演示](https://musetee.org/playgrounds/prism-ct/?lang=zh) · [研究示例](#研究示例) · [快速开始](#快速开始) · [Zenodo v0.2.0](https://doi.org/10.5281/zenodo.25641957)

## 工作流程

![从数字头颅的螺旋扫描，到有病灶和无病灶的重建图像，再到两种重建方法的 ROC 曲线。](docs/assets/workflow.png)

*图中展示四种重建方法中的两种。中间是 70 keV 无噪声扫描示例。右侧曲线来自 120 kVp 含噪扫描的[非预白化观察者（NPW）评分](studies/lesion_detectability/results/scores/scores_eval_p0.csv)，合并了 6 个病灶位置和 8 个球管起始角。*

1. **仿真扫描。** 在数字头颅模体中放入大小和对比度已知的病灶，分别模拟有病灶和无病灶的扫描。仿真考虑了 X 射线能谱、量子噪声和束硬化。
2. **三维重建。** 将同一组投影交给四种方法，分别是加权滤波反投影（WFBP）、层厚匹配的 WFBP、Katsevich Exact 1-PI 和频率分离混合重建（FS-Hybrid）。
3. **评估病灶检出能力。** 三种模型观察者对同一目标区域打分，分别采用固定参照、局部背景估计或视觉滤波。改变判定阈值，可以画出受试者工作特征曲线（ROC）。曲线下面积（AUC）反映评分区分有病灶和无病灶图像的能力。

**换个位置，病灶还容易检出吗？** 先合并所有位置和起始角的评分，评估跨条件的检出能力。再固定位置和角度，评估局部辨别能力。比较两者，有助于判断检出能力的变化来自背景更稳定，还是病灶本身更容易辨认。

## CT 仿真器

**固定头颅和病灶，改变扫描几何。** PRISM-CT 在每个探测器单元内追踪 4 条子射线，直接计算它们穿过连续三维头颅模体的路径，无需先将模体离散到重建网格上。两种 X 射线模型共用同一组水等效和骨等效路径。

![射线源沿螺旋轨迹运动，弧形探测器接收射线。同一组水等效和骨等效路径输入 70 keV 单能模型和 120 kVp 多能模型，后者可加入泊松噪声。](docs/assets/simulator.zh-CN.svg)

*扫描仪和闭顶头颅模体为示意图。两种能谱分别按各自的峰值归一化。*

| 输入 | 可在 Python 中设置的参数 |
|---|---|
| [扫描仪](src/research/head_cone_beam.py#L381-L454) | 探测器排数、通道数、等中心采样间距、源到等中心距离、源到探测器距离 |
| [螺旋扫描](studies/lesion_detectability/src/forward_recon/sites.py#L507-L558) | 螺距、每圈投影视角数、扫描圈数、球管起始角 |
| [模体与病灶](studies/lesion_detectability/src/forward_recon/sites.py#L51-L94) | 头颅模体（Closed-Dome 或 FORBILD）、病灶位置、直径和对比度 |
| [X 射线模型](studies/lesion_detectability/src/forward_recon/pipeline.py#L338-L355) | 70 keV 单能无噪声参考，或带束硬化校正的 120 kVp 多能扫描。后者可加入泊松噪声。 |

**扫描范围由什么决定？** 在宽锥束预设中，512 个通道对应的横向扫描视野直径约为 **279 mm**。320 排探测器在等中心的轴向覆盖宽度为 **192 mm**。

<details>
<summary>比较研究中三组扫描预设的锥角和进床距离</summary>

三组预设的螺距均为 1.0，等中心排间距均为 0.60 mm。最后一组将宽锥束预设中的源到等中心、源到探测器的距离均放大至原来的 5 倍，锥角和扇角随之缩小，每圈进床距离保持不变。

| 预设 | 排数 | 半锥角 | 每圈进床距离 |
|---|---:|---:|---:|
| 窄锥束 | 64 | 1.85° | 38.4 mm |
| 宽锥束 | 320 | 9.17° | 192 mm |
| 距离放大 5 倍 | 320 | 1.85° | 192 mm |

对于居中对称的弧形探测器，理想扫描视野直径为 `2R sin(γ)`。其中 `R` 为源到等中心的距离，`γ` 为半扇角。[宽锥束预设](src/scripts/run_head_ct_benchmark.py#L65-L72)有 512 个通道，等中心通道间距为 0.55 mm。代入 `R = 595 mm`，得到 `γ = 512 × 0.55 / (2 × 595) rad`。实际重建图像可以只覆盖其中一部分。

</details>

## 交互演示

[探索扫描几何](https://musetee.org/playgrounds/prism-ct/?lang=zh) · [物理实验室](https://musetee.org/playgrounds/prism-ct/physics.html?lang=zh) · [重建对比](https://musetee.org/playgrounds/prism-ct/reconstruction.html?lang=zh)

演示站可用于观察扫描几何、束硬化和噪声的影响。首页的圆轨迹 FDK 动画用于教学。下文的病灶检出研究采用螺旋扫描。

<details>
<summary>预览交互演示首页</summary>

[![打开圆轨迹扫描动画和重建对比工具。](docs/assets/prism_ct_hero.png)](https://musetee.org/playgrounds/prism-ct/?lang=zh)

</details>

## 研究示例

### AUC 提高，病灶就更清楚了吗？

主要任务是在闭顶头颅模体（Closed-Dome）的后颅窝检出一个直径 6 mm、比周围组织高 10 HU 的病灶。我们选取了 6 个病灶位置和 8 个球管起始角。宽锥束扫描采用 320 排探测器，半锥角为 9.17°，螺距为 1.0。

![真值、WFBP 和 FS-Hybrid 的无病灶与有病灶图像。最后一行是相减后留下的病灶信号。](docs/assets/example_slices.png)

*这张 70 keV 无噪声示例的起始角为 0°。在全部 48 种位置和角度组合中，这一组合的 WFBP 背景最暗。减去无病灶图像后，两种方法留下的病灶信号几乎相同。*

### 背景更稳定，跨位置和角度的检出能力更强

主要观察者（NPW）以固定的脑组织 CT 值为参照。FS-Hybrid 减小了不同位置和起始角之间的背景波动。合并全部评分后，观察者更容易区分有病灶和无病灶的图像。

| Closed-Dome 头模，6 mm，+10 HU | WFBP | FS-Hybrid |
|:--|--:|--:|
| 各位置和角度的背景误差范围 | 50.1 HU | **5.6 HU** |
| 重建出的病灶对比度（真值 9.21 HU） | 8.72 HU | 8.77 HU |
| AUC，合并全部位置和角度 | 0.701 | **0.995** |
| 可检测性 *d*′，合并全部位置和角度 | 0.67 | **3.59** |
| AUC，相同位置和角度 | 1.000 | 0.999 |
| 可检测性 *d*′，相同位置和角度 | **5.90** | 4.69 |

固定位置和角度后，两种方法的 AUC 都接近 1。检出指数 *d*′ 衡量两组评分的间距相对于评分波动有多大。FS-Hybrid 在病灶尺度上的噪声更强，*d*′ 从 5.90 降至 4.69。

**如何验证背景的作用？** 保留 WFBP 的病灶信号和噪声，只把背景偏移换成 FS-Hybrid 的对应值。合并 AUC 就从 0.701 升到 0.999。

### 哪些条件会改变比较结果？

![不同位置和球管起始角下的背景误差，以及合并和匹配条件下的检出能力。](docs/assets/study_mechanism.png)

*左图中每个点代表一个起始角，采用经过束硬化校正的 120 kVp 无噪声扫描。右图比较两种统计方式，一种合并所有条件，另一种在相同位置和角度内比较。*

主要观察者的合并 AUC 差值为 +0.293（95% 置信区间 +0.291 至 +0.296，按舍入前数值计算）。固定位置和角度后，平均差值为 −0.0008（95% 置信区间 −0.0016 至 −0.0002）。

![三种模型观察者在四种条件下的合并 AUC 差值。](docs/assets/study_conditions.png)

*图中为 FS-Hybrid 减去 WFBP 的差值及 95% 置信区间。主要数据集包含 6 个位置，其余各行包含 2 个位置。只比较相同的两个位置时，宽锥束下 NPW 的增益为 +0.267。*

- **观察者。** 当观察者就近估计背景（中心与周边对比）或通过视觉滤波抑制低频（NPWE）时，优势缩小或反转。
- **扫描几何。** 在两组窄锥束对照中，NPW 的增益分别降至 +0.002 和 +0.004。
- **病灶对比度。** 在 S0 和 S2 两处，直径 6 mm 的病灶从 +10 HU 提高到 +20 HU 后，增益从 +0.263 降至 +0.096。直径增至 14 mm 的影响较小。

<details>
<summary>研究边界与其他发现</summary>

- **只有仿真。** 研究使用两个数字头模，没有患者、人工阅片或商用扫描仪数据，也没有模拟散射、运动和焦点尺寸。
- **这是有意设计的压力测试。** 宽锥角和螺距 1.0 用来产生较强的伪影。在测试的三种螺距中，WFBP 在 1.0 时误差最大。
- **置信区间只反映噪声。** 结果只适用于这些解剖结构、位置和角度，没有做多重比较校正。
- **FS-Hybrid 也有伪影。** Exact 1-PI 会在 FORBILD 头模的均匀组织中留下一个小的假暗点，FS-Hybrid 继承了其中一部分。
- **第二个头模的位置不同。** FORBILD 的病灶位于眼眶附近的颅底，不在后颅窝。

</details>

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

## 复现分析

[研究说明](studies/lesion_detectability/README.md)列出了扫描设计、随机种子和 GPU 运行命令。五个数据集共包含 5,888 次含噪扫描、23,552 个重建体和 110,592 个观察者评分。发布的 36,864 条记录中，每条包含三种评分。

| 检查内容 | 命令 | 4 核 CPU 用时 |
|:--|:--|:--|
| 核对 159 项报告数字与发布结果 | `bash scripts/reproduce_study.sh values` | 几秒 |
| 从 36,864 条观察者打分重算全部 22 份统计表与 JSON | `bash scripts/reproduce_study.sh statistics` | 约 2 分钟 |
| 从模体到 16 项背景误差，完整走一次无噪声 70 keV 扫描 | `bash scripts/reproduce_study.sh scan` | 约 4 分钟 |
| 重绘 README 数据图（`study_mechanism.png`、`study_conditions.png`） | `python scripts/plot_study_figures.py` | 几秒 |

### 复现范围

- **CPU。** 可重算评分统计和置信区间，运行一次无噪声扫描并核对 16 个背景误差值，容差为 0.02 HU。图表命令重绘两张统计图。
- **GPU。** 从头运行 120 kVp 含噪扫描、两遍束硬化校正和三维重建，需要 CUDA 和 `diffct >= 2.5.4`。研究采用 FP32，关闭 TF32。
- **数据边界。** 仓库未附原始三维缓存。可以核对已发布的机制分析数值，但完整重算需要重建缓存。WFBP 参数扫描和 FreeCT_wFBP 对照仅提供比较结果。

[早期几何基准](docs/geometry-benchmark.md)涵盖圆轨迹和迭代重建。该基准与这里的螺旋扫描病灶检出研究分别报告。

## 引用与许可

[Zenodo 归档 v0.2.0](https://doi.org/10.5281/zenodo.25641957) · [引用信息](CITATION.cff) · [Apache 2.0](LICENSE) · [第三方声明](NOTICE)

*A task-based framework for evaluating low-contrast lesion detectability in simulated wide-cone helical head CT.*
