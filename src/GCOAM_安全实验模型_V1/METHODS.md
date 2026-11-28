# 方法说明

## 数据层

安全模型新增的直接导出CSV和基准研究图保存在本模块 `data/raw`；与总工程重复的Origin、流式PDF和预览图只在项目根目录 `data/raw_experiment_sources` 保留一个原件。整理后的逐复孔数据位于 `data/processed`，来源映射见 `provenance/source_registry.csv`。

## 统计层

- 使用固定随机种子20260916与5000次非参数bootstrap。
- 溶血用直接CSV中的OD按对照公式重算，并与Origin导出的溶血率交叉核对；MTT使用直接CSV中的逐复孔活力。二者均以复孔重采样生成均值95%区间。
- 炎症因子对每组复孔重采样，并计算方向性恢复：`(Hypoxia - Treatment)/(Hypoxia - Control)`；高值为好的指标使用等价方向式，最后截断到0--1。
- 流式相似度为 `1 - sqrt(Jensen-Shannon divergence / ln(2))`。

## 决策层

硬门槛只由溶血与MTT置信区间决定。连续证据分的默认权重为0.30/0.30/0.25/0.15，并用Dirichlet权重扰动给出权重敏感性区间。连续得分只用于候选比较，不表示真实不良事件概率。
