# GCO@AM主动学习V2版Pareto候选最终复算

本阶段冻结已经通过6点确认集的286行代理模型和新版Pareto候选，不再重训。程序直接读取新版6个候选和34项复算队列，使用同一二维生物膜有限体积模型完成最终验证。

```text
pip install -r requirements.txt
python freeze_updated_baseline.py
python run_pareto_v2_revalidation.py
```

输出包括：

- 六候选0.2 μm nominal结果；
- 全部34项复算结果；
- 0.4/0.2/0.1 μm网格比较；
- 源强和H₂O₂衰减±10%扰动结果；
- nominal及网格检查的原始二维场；
- 求解器质量表、配置哈希、运行日志和图表。

完成后，nominal表会复制到`GCOAM_外部验证与闭环更新/data/pareto_v2_nominal_results.csv`，再由冻结的评价程序计算独立代理误差。
