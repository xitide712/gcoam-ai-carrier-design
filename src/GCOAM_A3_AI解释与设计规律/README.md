# GCO@AM A3：AI解释与设计规律

本目录只负责解释主动学习后 286 组代理模型学到的设计规律，不运行二维 V2、Monte Carlo 或新的 Pareto 优化。

安装依赖并运行：

```text
python -m pip install -r requirements.txt
python run_interpretability.py
```

输出包括模型性能汇总、六输出参数重要性、全部输入的单变量部分依赖、四组二维部分依赖响应面，以及 BAL-01 的设计权衡图。

部分依赖只描述冻结数据范围内的模型关联，不证明生物学因果关系。

首先阅读 `AI模型解释报告.md`。程序不会修改冻结的训练数据、代理模型、Pareto候选或二维V2结果。
