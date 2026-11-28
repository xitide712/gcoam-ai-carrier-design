# GCO@AM V2批量仿真设计

本文件夹使用固定随机种子生成256组最大间距拉丁超立方设计，并逐组调用相邻的 `GCOAM_生物膜耦合模型_V2` 求解器。256是便于后续训练、交叉验证和分批追加的样本量。

## 输入维度

生物膜厚度、载体相对穿透深度、有效源强、H₂O₂/O₂/葡萄糖扩散折减、H₂O₂衰减、O₂/葡萄糖消耗和GOx活性，共10个参数。

## 输出

- `design_matrix.csv`：仅输入参数。
- `simulation_outputs.csv`：仅仿真输出和收敛状态。
- `modeling_dataset.csv`：机器学习直接使用的输入—输出合并表。
- `high_resolution_validation.csv`：8个代表条件的粗细网格复算。
- `sampling_metadata.json`：种子、设计质量、相关性和验证误差。

## 运行

保持本文件夹和 `GCOAM_生物膜耦合模型_V2` 位于同一目录，然后运行：

```text
pip install -r requirements.txt
python run_batch_design.py
```

批量结果用于代理模型，不应被称为新增湿实验数据。所有标签都属于“机制模型生成的合成仿真数据”。
