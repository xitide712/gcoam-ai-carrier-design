# GCOAM 安全模型 V1

本包把现有实验数据整理为一个可复现的“实验安全证据模型”，不是临床风险预测模型。

## 建模顺序

1. **S1 溶血硬约束**：按 `(样品OD-阴性OD)/(阳性OD-阴性OD)*100%` 计算，95% bootstrap上限须不超过5%。
2. **S2 MTT硬约束**：使用Origin直接导出的逐复孔细胞活力，95% bootstrap下限须不低于80%。
3. **S3 流式辅助证据**：比较Q1--Q4分布与C组的Jensen-Shannon相似度；因门控语义和重复数未确认，不作凋亡结论、不进入硬门槛。
4. **S4 炎症恢复证据**：IL-6/TNF-alpha按下降为好，IL-10/TGF-beta按上升为好，计算从Hypoxia向Control恢复的0--1分数。

## 模型外证据

基准研究图4.42的五器官HE切片保留为定性验证，不设模块编号、不计算分数、不参与硬门槛或综合评分。

## 一键运行

Windows：双击 `run_model.bat`，或在PowerShell执行 `./run_model.ps1`。

结果位于 `outputs/tables`、`outputs/figures` 和 `outputs/safety_summary.json`。来源位于 `provenance/source_registry.csv`；每个数值表均保留 `source_id`。

## 重要限制

- 溶血和MTT已替换为Origin直接导出的CSV，原OPJU和实验图同时保留，可追溯到SRC-S13和SRC-S14。
- MTT细胞类型、处理时间、空白扣除和原项目活力公式仍需确认。
- ELISA样品类型、浓度单位、稀释倍数与组别对应仍需确认。
- 流式缺少FCS、门控图、通道定义和生物学重复，故只有辅助相似度。
- 新提供的三张图片属于溶血和MTT；五器官HE图仅作为模型外定性证据。
- 当前样本量很小，采用透明规则、bootstrap与敏感性分析，不使用复杂机器学习。
