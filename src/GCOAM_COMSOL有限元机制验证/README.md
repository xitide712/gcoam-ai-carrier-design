# COMSOL 有限元机制验证

本模块提供 COMSOL Multiphysics 6.4.0.293 工程、108组 pH/几何 H2O2 释放—扩散扫描和结构化结果。

## 文件位置

- 工程：`models/comsol/GCOAM_COMSOL_H2O2_pH几何扫描_108组_v1.mph`
- 原始结构化扫描：`data/comsol/COMSOL_H2O2_pH几何扫描_108组.csv`
- 原始文本导出：`data/comsol/COMSOL_108组原始导出.txt`
- 汇总和图：`results/comsol/`
- 证据边界：`src/GCOAM_COMSOL有限元机制验证/EVIDENCE_BOUNDARY.md`

## 使用边界

工程只包含 H2O2 稀物质传递以及 pH/几何参数扫描，没有 O2、葡萄糖或生物膜反应耦合。它可以支持“有限元验证了 pH/几何对 H2O2 释放—扩散的影响”，不能称为 BAL-01、UNI-06 或 LOW-05 的完整候选级 V2 安全验证，也不能把108行并入 GP/RF/XGBoost 训练集。
