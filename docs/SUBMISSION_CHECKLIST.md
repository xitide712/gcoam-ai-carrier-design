# 代码提交要求核对表

依据附件 5《第一届全球大学生生命科学挑战赛代码提交要求》核对：

| 要求 | 状态 | 位置/说明 |
|---|---|---|
| README、环境、完整命令 | 已完成 | `README.md` |
| 固定依赖版本 | 已完成 | `requirements.txt` |
| 数据说明、来源、用途、划分、防泄漏 | 已完成 | `data/DATA_CARD.md` |
| 核心源代码与配置 | 已完成 | `src/` |
| 最终模型权重/参数 | 已完成 | `models/` |
| 主运行入口 | 已完成 | `main.py` |
| 训练入口 | 已完成 | `train.py` |
| 设计/筛选入口 | 已完成 | `design.py`、`screen.py` |
| 标准最终结果 | 已完成 | `results/results.csv` |
| 靶向与安全实测回填 | 已完成 | `results/GCOAM_靶向与安全证据汇总.xlsx`；MTT最低平均值94.02%，最大平均溶血率3.508% |
| COMSOL有限元机制证据 | 已完成 | `models/comsol/`、`data/comsol/`、`results/comsol/`；不冒充候选级V2验证 |
| 训练/验证日志、随机种子 | 已完成 | `logs/` 与各配置文件 |
| Model Card | 已完成 | `models/MODEL_CARD.md` |
| Notebook | 合规省略 | 主入口已覆盖完整流程，说明见 `notebooks/README.md` |
| 三维结构 PDB/CIF | 不适用 | 本项目优化参数化复合载体与空间场，不提交分子三维结构候选 |
| 数据/资源/开发辅助披露 | 已完成代码包说明 | `data/DATA_CARD.md`、`docs/THIRD_PARTY_SOFTWARE.md`、`docs/AI_ASSISTANCE_DISCLOSURE.md` |
