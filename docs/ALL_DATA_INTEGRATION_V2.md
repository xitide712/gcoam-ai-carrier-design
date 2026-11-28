# 全数据整合说明

本项目将两批实验来源中与模型和证据核验有关的文件保留在 `data/raw_experiment_sources/`，并通过 `all_data_integration.py` 生成可计算的来源清单和实验汇总表。纯过程问答、缓存和重复展示文件不进入正式提交包。

## 已纳入计算的实验端点

- 递送与抗生物膜：结晶紫、CFU；
- 安全：溶血、MTT相对代谢信号、流式凋亡、IL-10、IL-6、TGF-beta、TNF-alpha；
- 反应：GOx不同葡萄糖浓度下吸光度变化；
- 靶向：基准研究Transwell细菌层/HUVEC层荧光富集、新增金黄色葡萄球菌/大肠杆菌三个ROI值、两张原始TIFF的空间图像特征；
- 机制数据源：CaO2 pH响应、溶氧、葡萄糖酸、级联反应速率、浓度、运动坐标、运动轨迹、运动速度、MSD等Origin工作簿均作为原始来源资产保留，并由基准研究数字化曲线和已冻结机制模型共同参与现阶段计算。

## 输出

- `results/all_source_manifest.csv`：每一个源文件的批次、路径、大小、SHA-256和用途；
- `results/all_experimental_data_summary.csv`：从全部可结构化实验数据得到的派生指标；
- `results/targeting_scores.csv`：用新增金葡/大肠ROI比值更新后的靶向证据评分；
- `results/safety_screen_results.csv`：候选级计算约束与平台级安全证据；
- `results/integrated_results.csv`：递送、靶向和安全的统一候选清单。

## 解释规则

同哈希的 MTT 与溶血 OPJU 是同一原始文件的重复交付，在来源清单中保留两次来源，但在统计汇总中不增加独立重复数。平台湿实验数据用于验证 GCO@AM 平台，不被错误表述为六个参数化候选均已完成湿实验。

靶向模型同时报告比值的三种描述：均值之比用于与原汇总表一致，配对比值均值用于直观展示，对数几何均值用于与Transwell结果做逆方差融合。图像块空间交叉验证不是独立生物批次验证。
