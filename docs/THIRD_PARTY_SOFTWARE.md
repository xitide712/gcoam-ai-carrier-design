# 第三方软件说明

本项目使用 Python、NumPy、pandas、Matplotlib、Pillow 与 XGBoost。版本冻结在 `requirements.txt`；主运行流程不调用外部 API、商业平台或在线大模型。COMSOL Multiphysics 6.4.0.293 用于 H2O2 pH/几何释放—扩散机制验证，`.mph` 工程和结构化导出随包提交；复核 COMSOL 工程需要可用的 COMSOL 6.4 环境。

开发过程中使用了 OpenAI Codex 桌面工具辅助代码检查、文档整理、数据来源审计和提交包清理。它未生成或替代湿实验观测，也未作为候选生成或运行时推理服务。具体披露见 `AI_ASSISTANCE_DISCLOSURE.md`。

基准研究图表和外部参考资料仅作为研究依据。证据矩阵中的每项主张均保留 DOI 或来源定位；不得把未报告的受体、原始数据或长期安全结论补写为事实。
