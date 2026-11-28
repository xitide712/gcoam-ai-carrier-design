# GCO@AM代理模型主动学习V2版

本版本不覆盖原256组冻结模型。训练数据为：

- 原始最大间距LHS：256点；
- 已经完成独立误差评价的Pareto nominal点：6点；
- 主动学习更新点：24点；
- 合计：286点。

另有6个在运行V2前已经锁定的主动学习确认点，明确排除在本训练集之外，用于更新后的二次外部确认。

训练顺序：

```text
python train_surrogates.py
python calibrate_uncertainty.py
python add_xgboost.py
```

GP、RF和XGBoost继续使用相同的五折划分与目标变换。更新后不能只报告交叉验证成绩，还必须报告6个锁定确认点的误差。
