# GCO@AM：AI辅助复合递送载体设计

## 项目定位

本项目面向“赛道四：递送载体设计”，围绕基准研究中的 GCO@AM 复合载体，建立“参考资料定量证据—反应动力学—二维反应扩散—生物膜耦合—批量仿真—代理模型—多目标优化—独立数值复核”的闭环。输出是六个参数化载体候选及其 V2 数值指标，不宣称替代湿实验疗效或临床安全结论。

重要说明：本提交目录中的二维 V2 主结果来自自编 Python 有限差分求解器。靶向评分和安全约束已接入统一入口；靶向分数属于 GCO@AM 平台级基准研究证据，不能用于声称六个候选之间存在已测得的靶向差异。COMSOL 工程作为独立交叉验证层接入，不替换冻结 Python V2 基线。

## 环境

- 已冻结复现实验环境：Python 3.13.5，Linux x86_64；
- 依赖版本见 `requirements.txt`；CPU 即可运行，不需要 CUDA；
- 已记录的代理模型训练约 291 s；二维 V2 单个名义点通常约 1–2 s，具体取决于硬件。

安装：

```text
python -m pip install -r requirements.txt
```

## 一键入口

最快复核并重新生成候选清单：

```text
python main.py
```

输出：`results/results.csv`、`results/targeting_scores.csv`、`results/safety_screen_results.csv` 和逐候选总表 `results/integrated_results.csv`（UTF-8 BOM，便于 Excel 打开）。

重新训练 286 点 GP/RF/XGBoost 代理模型：

```text
python train.py
```

重新运行 NSGA-II、多目标筛选与冻结二维 V2 复算：

```text
python design.py
```

也可使用等价入口 `python screen.py`。完整重算后再执行 `python main.py` 可刷新标准候选表。

## 输入、输出与版本

- 原始建模数据：`data/modeling_dataset_original_256.csv`；
- 主动学习混合数据：`data/modeling_dataset_augmented_286.csv`；
- 最终模型：`models/`；
- 六个候选的冻结 V2 指标：`results/pareto_v2_nominal_results.csv`；
- 10,000 次/候选的代理模型压力测试：`results/robustness_ranking.csv`；
- 标准提交结果：`results/results.csv`；
- 靶向评分结果：`results/targeting_scores.csv`；
- 安全约束结果：`results/safety_screen_results.csv`；
- 递送—靶向—安全合并结果：`results/integrated_results.csv`；
- 外部参考证据：`data/external_literature_evidence.csv`；
- 训练、运行和环境记录：`logs/`；
- 方法、证据边界、第三方软件说明和提交检查：`docs/`；
- 靶向与安全证据汇总：`results/GCOAM_靶向与安全证据汇总.xlsx`；
- COMSOL 6.4 有限元机制工程、108组扫描数据和结果：`models/comsol/`、`data/comsol/`、`results/comsol/`；
- 全部核心源代码、配置、图和分阶段输出：`src/`。

其中 `src/GCOAM_安全实验模型_V1/` 为本次并入的详细实验安全证据模型，包含溶血、MTT、炎症和流式辅助分析。它与 `src/GCOAM_靶向与安全规则模型/safety_model/` 的分工不同：前者解释平台级实验安全证据，后者对六个候选执行计算工程约束。

固定版本标识为 `frozen-2D-V2-2026-09-13`。随机种子、参数边界、目标和约束分别记录于各阶段配置文件及日志中。

## 数据划分与泄漏防控

原始 256 个最大间距 LHS 点用于五折交叉验证；24 个主动学习点与 6 个已经完成独立误差评价的 Pareto 名义点进入更新训练集，共 286 点；另有 6 个在 V2 运行前锁定的确认点不参与训练，用于二次外部确认。最终六候选的 V2 复算不回流训练。完整说明见 `data/DATA_CARD.md`。

## 关键结论与边界

- 六个候选均完成名义二维 V2 求解；求解收敛且场非负。
- 每个候选完成 10,000 次独立参数扰动压力测试，共 60,000 次。该排名是代理模型压力测试估计。
- BAL-01 在该压力测试下保守达标概率为 100%，中位排名第 2，进入前三概率 95.85%。
- LOW-05 达标概率为 88%，主要风险是氧浓度下界跌破 0.12 mM。
- 18 个最不利参数组合已用冻结二维 V2 求解器独立复算；低氧输出暴露出代理误差，因此不得把 Monte Carlo 排名表述为全部由二维 PDE 逐次求解得到。
- 靶向性结论支持金黄色葡萄球菌相对大肠杆菌及细菌层相对HUVEC层的表型富集；重复级统计融合、ROI留一法、空间块精确置换、简单阈值对照、特征消融和100,000次不确定性传播已接入。当前仍不支持未测定的特异性受体机制或候选间实测靶向差异。
- 平台级安全实测中，0–250 μg/mL 的最低平均细胞活力为 94.02%，400 μg/mL 的最大平均溶血率为 3.508%；二者用于平台级支持，不能外推为六个候选均已完成独立湿实验验证。
- COMSOL 工程提供 108 组 pH/几何条件下的 H2O2 释放—扩散机制验证，不含 O2、葡萄糖或生物膜反应耦合，也不替代 Python V2 候选级复算。

## 第三方模型与软件

本项目未调用商业 API 或闭源模型生成候选。代理模型为自行训练的高斯过程、随机森林和 XGBoost；多目标优化使用项目内实现的 NSGA-II；二维反应扩散由项目内数值求解器完成。COMSOL 6.4 用于独立的 H2O2 释放—扩散机制验证。Python 包、COMSOL 和开发辅助工具的使用边界见 `docs/THIRD_PARTY_SOFTWARE.md` 与 `docs/AI_ASSISTANCE_DISCLOSURE.md`。

## 真实性核验

评测方可运行 `python main.py` 比对 `results/results.csv`，或运行 `python design.py` 重算候选及 V2 指标。A4 中 5 个指定复跑案例与冻结场指标的最大差为机器舍入级；BAL-01 的 0.2 μm 与 0.1 μm 网格六项指标相对差均低于 0.20%。文件哈希见项目根目录 `MANIFEST.csv`，重复原始来源与唯一物理副本的对应关系见 `data/duplicate_source_references.csv`。
