# GCO@AM多目标优化与Pareto筛选——主动学习V2版

本文件夹使用已经通过6点锁定确认集检验的286行主动学习混合代理模型运行NSGA-II，不覆盖原256行模型和原Pareto结果。GP预测平滑连续输出，XGBoost预测空间覆盖率和缺氧改善，RF用于入选候选的模型分歧核验。优化程序直接读取XGBoost标准JSON树，不依赖平台相关的XGBoost二进制运行库。

## 运行

保持本文件夹与`GCOAM_代理模型训练`、`GCOAM_批量仿真设计`位于同一目录：

```text
pip install -r requirements.txt
python optimize_pareto.py
```

固定随机种子、全部变量边界、目标、约束和遗传算法参数记录在`optimization_config.json`中。

## 输出

- `pareto_front_full.csv`：全部可行非支配解；
- `selected_candidates.csv`：平衡型、疗效型、覆盖型、供氧型、低剂量型和均匀暴露型候选；
- `v2_revalidation_queue.csv`：高分辨率V2复算与扰动敏感性任务；
- `convergence_history.csv`：每代收敛记录；
- `optimization_summary.json`：运行摘要和约束定义；
- 三张图：Pareto权衡、代表候选雷达图和收敛轨迹。

所有结果均为V2仿真代理预测，不等同于湿实验疗效或生物安全结论。
