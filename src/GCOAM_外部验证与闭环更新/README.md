# GCO@AM 外部验证与闭环更新

当前状态：**计算闭环已完成**。

主流程为：原始 256 组训练 → 首轮 Pareto → 冻结候选的二维 V2 外部复算 → 缺氧误差触发主动学习 → 30 点 V2 增样（24 更新 + 6 锁定确认）→ 286 组重训 → 锁定确认通过 → 更新 Pareto → 最终 V2 复算。

最终判定：`REVIEW_WITHOUT_RETRAINING`。最终 36 个验证项中 33 项通过、3 项缺氧指标需要复核、0 项再次触发主动学习。最终候选陈述应使用二维 V2 实值。

主推荐：`BAL-01` 平衡方案。`EFF-02` 仅作为效能上界，`LOW-05` 作为低剂量反例/对照。

首先阅读：

1. `GCOAM_数据AI闭环最终报告.md`
2. `results/final_candidate_roles.csv`
3. `results/locked_confirmation_summary.csv`
4. `results/final_pareto_validation_summary.csv`
5. `results/final_pareto_validation_decision.json`

固定质量判断线保存在 `retrain_decision_rules.json`。连续输出相对误差 ≤10% 可接受、>20% 触发主动学习；覆盖率和缺氧改善绝对误差 ≤0.10 可接受、>0.15 触发主动学习。所有 V2 任务还必须收敛、相对残差 ≤1×10⁻⁸且场变量非负。

这些判断线是内部计算质量规则，不是实验疗效或临床安全阈值。
