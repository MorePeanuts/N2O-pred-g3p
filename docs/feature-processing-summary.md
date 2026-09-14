# 当前特征处理

当前版本已迁移到 `schema_version=2`，以新 CSV 中的 `C/N` 和 `rotation crop` 为准。完整字段、转换、阶段划分和模型输入说明统一维护在 [README](../README.md#新数据的特征合同)，避免多份文档互相矛盾。

与旧版相比：

- 静态数值为 Clay、BD、pH、SOC、C/N；不再要求 CEC、TN。
- 静态分类为 crop_class、rotation crop；两者分别经过 Embedding 进入初始隐藏状态 MLP。
- RF 仍使用 Total N amount；LSTM 使用 Split N amount 和 ferdur。
- scaler 和分类词表只拟合训练集，随模型保存。
- 每日网络输出通过 observation_indices 对齐所有原始观测；非实测日不产生标签，同日重复观测不丢失。
- 未知前茬不等同于无前茬；冲突前茬生成检查报告。
- 蔬菜保持单一类别，不根据具体菜种新增阶段。
