# GCO@AM 靶向评分与安全约束模型 v2

本目录完成三个模块：靶向评分模型、安全约束模型、外部文献数据补全。

## 科学边界

- 当前项目只有少量靶向/安全汇总证据，未达到规划PPT要求的独立样本量，因此本版不是训练得到的GP/RF/XGBoost模型。
- 靶向模型是可复现的证据约束评分器；安全模型是硬门槛与证据覆盖度模型。
- 外部文献仅用于确认序列来源、阈值、字段和方法，不替代本项目湿实验原始数据，也不与基准研究资料数据混作训练样本。
- 二维V2中的O2、葡萄糖和H2O2指标属于计算筛选代理；它们不能单独证明细胞或动物安全。

## 目录

- `targeting_model/`：靶向评分代码、配置、基准研究案例与结果。
- `safety_model/`：安全约束代码、配置、六候选输入与结果。
- `data/`：外部文献证据和模型字段字典。
- 项目根目录的 `results/GCOAM_靶向与安全证据汇总.xlsx`：修正后的答辩与证据复核工作簿。

## 一键复现

在本目录执行：

```powershell
python targeting_model/targeting_score.py --input targeting_model/reference_cases.csv --output targeting_model/targeting_scores.csv
python safety_model/safety_constraints.py --input safety_model/candidate_inputs.csv --output safety_model/safety_screen_results.csv
python tests/run_tests.py
```

## 当前结论

- GCO@AM的细菌层/HUVEC层荧光比为11.643倍，金葡菌/大肠杆菌ROI均值比为5.205倍，融合综合靶向倍数为7.737倍（95%区间6.368–9.399）。模型给出“强靶向证据、证据完整度高”。原图空间四折AUC为0.996，但仍不能把图像块当成独立生物学重复，也不能用于六个候选之间的靶向差异排名。
- 六个Pareto候选中，BAL-01、EFF-02、COV-03、OXY-04、UNI-06通过保守计算约束；LOW-05的O2 2.5%分位数为0.1171 mM，低于0.12 mM计算筛选线，标为警戒/不通过。
- 平台级湿实验支持为：0–250 μg/mL HUVEC最低平均活力94.02%，高于80%项目门槛；400 μg/mL最大平均溶血率3.508%，低于5%门槛；GCO@AM缺氧条件下凋亡率3.85%；主要脏器H&E未见明显变化。上述证据不能自动外推为每个参数候选均安全。
