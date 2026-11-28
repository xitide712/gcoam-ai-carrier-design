# 文件索引

| 路径 | 内容 | 用途 |
|---|---|---|
| `README.md` | 环境、命令、输入输出和结论边界 | 评测首读 |
| `requirements.txt` | 固定依赖版本 | 环境复现 |
| `main.py` / `predict.py` | 一键生成标准结果与三模型合并结果 | 主运行入口 |
| `train.py` | 286点GP/RF/XGBoost训练入口 | 训练复现 |
| `design.py` / `screen.py` | NSGA-II与二维V2复算入口 | 设计和筛选复现 |
| `data/` | 建模数据、原始实验来源、数据字典与去重记录 | 数据溯源 |
| `src/` | 分阶段代码、配置、图、场文件和中间结果 | 全流程复核 |
| `models/` | 冻结模型与Model Card | 最终模型提交 |
| `results/results.csv` | 六个载体候选的标准清单 | 最终结果 |
| `results/integrated_results.csv` | 递送、靶向、安全合并结果 | 三模型总表 |
| `results/GCOAM_靶向与安全证据汇总.xlsx` | 修正后的靶向与安全实测证据 | 答辩与证据复核 |
| `results/robustness_ranking.csv` | 每候选10,000次代理压力测试 | 不确定性分析 |
| `results/worst_case_v2_results_completed.csv` | 18个最不利点二维V2复算 | 数值复核 |
| `models/comsol/`、`data/comsol/`、`results/comsol/` | COMSOL 6.4 工程、108组机制扫描及图表 | 独立有限元机制证据 |
| `logs/` | 训练、求解、环境和随机种子记录 | 可复现性 |
| `docs/` | 完成报告、限制、第三方软件说明和提交检查 | 答辩与合规 |
| `MANIFEST.csv` | 全项目文件大小和SHA-256 | 完整性校验 |

## 三个模型的位置

- 递送模型：`src/GCOAM_零维动力学模型/`、`src/GCOAM_二维反应扩散模型/`、`src/GCOAM_生物膜耦合模型_V2/`、代理模型和Pareto相关目录。
- 靶向模型：`src/GCOAM_靶向与安全规则模型/targeting_model/`。
- 安全模型：`src/GCOAM_安全实验模型_V1/`保存平台级详细实验证据；`src/GCOAM_靶向与安全规则模型/safety_model/`保存候选级安全约束。
- COMSOL机制验证：`src/GCOAM_COMSOL有限元机制验证/`保存证据边界；工程位于`models/comsol/`。
