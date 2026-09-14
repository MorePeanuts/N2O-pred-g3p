# N₂O 排放预测：休耕期 RF + 生长季 LSTM

当前版本在生长季 LSTM 的静态分支中加入 `rotation crop`（前茬作物），保留现有三层、256 隐藏单元的 LSTM。一个共享 LSTM 处理所有作物季，一个 RF 处理 `crop_class=fallow` 的观测。蔬菜统一为 `vegetables`，不额外拆分菜种或推断季次。

## 快速使用

```bash
uv sync

# 数据检查和预处理；也可以跳过这一步，训练直接读取 CSV
uv run n2o-pred data --dataset datasets/test_dataset.csv \
  --output datasets/test_dataset_processed.pkl

# 两阶段模型，默认按文献分组，约 80% / 10% / 10%
uv run n2o-pred train --model hybrid --dataset datasets/test_dataset.csv \
  --seed 42 --output outputs/rotation-42 --device auto

# 单独训练生长季 LSTM 或休耕期 RF
uv run n2o-pred train --model rnn-daily --dataset datasets/test_dataset.csv --seed 42
uv run n2o-pred train --model rf --dataset datasets/test_dataset.csv --seed 42

# 同样本基线比较：RF 与 LSTM 都使用全部观测；施肥特征仍不同
uv run n2o-pred train --model rf --phase all --seed 42 --output outputs/baseline-rf
uv run n2o-pred train --model rnn-daily --phase all --seed 42 --output outputs/baseline-lstm
uv run n2o-pred compare --models outputs/baseline-rf outputs/baseline-lstm \
  --output outputs/baseline-comparison

# 新数据预测：有无 Daily fluxes 都支持，输出保持原观测 ID
uv run n2o-pred predict --model outputs/rotation-42/split_42 \
  --dataset datasets/test_dataset.csv --output outputs/rotation-predictions.csv

# 开发验证：小模型、两轮训练，不用于报告模型准确率
uv run n2o-pred train --model hybrid --dataset datasets/test_dataset.csv \
  --seed 42 --device cpu --max-epochs 2 --hidden-size 16 --num-layers 1 \
  --embedding-dim 4 --batch-size 8 --n-estimators 10 --output outputs/rotation-smoke

uv run python -m unittest discover -s tests -v
```

`--device auto` 有 CUDA 时使用 CUDA，否则使用 CPU。`--max-split N` 运行多个划分，`--seed-from summary.json` 复用种子；`--max-workers` 控制进程并行数。CPU 默认每个进程一个 PyTorch 计算线程，可用 `--torch-threads` 调整。输出目录非空时拒绝覆盖；请为新实验选择新目录。

## 新数据的特征合同

| 类别 | 字段 |
|---|---|
| 静态数值 | `Clay`, `BD`, `pH`, `SOC`, `C/N` |
| 静态分类 | `crop_class`, `rotation crop` |
| RNN 动态数值 | `Temp`, `Prec`, `ST`, `WFPS`, `Split N amount`, `ferdur` |
| RF 动态数值 | `Temp`, `Prec`, `ST`, `WFPS`, `Total N amount` |
| 动态分类 | `fertilization_class`, `appl_class` |
| 组织字段 | `No. of obs`, `Publication`, `control_group`, `sowdur` |
| 标签 | `Daily fluxes`（训练必需，预测可缺失） |

这是以新 CSV 为准的特征合同：使用 `C/N`，不再要求或虚构已移除的 `CEC`、`TN`。RF 使用分类 one-hot 编码；LSTM 的当前作物和前茬分别使用 Embedding，拼接土壤特征后由原有 MLP 生成初始隐藏状态。

- `rotation crop` 表示紧接着上一季作物，不自动将某地的“轮作制度”当作确定前茬。
- `Winter wheat/Wheat → wheat`、`Summer maize/Corn → maize`、具体菜种 `→ vegetables`；这里的斜线是列举别名，真实单元格中的复合作物描述另行处理。
- 空前茬为 `unknown`，明确无前茬为 `none`。`Rice-wheat rotation`、`Maize/Soybean...` 等不能唯一确定前茬的文字归为 `unknown`。
- 每个阶段中只有一个已知前茬时可补齐该阶段空值；若存在多个互相冲突的已知前茬，整个阶段设为 `unknown`，并输出冲突记录。不会用多数投票编造标签。
- 数值必填项缺失的行不用于训练；保留原始 CSV，在 `data/rejected_rows.csv` 记录排除原因。只填前茬的占位行不会被当作通量样本。

## 序列、划分和监督

1. CSV 中同一 `(Publication, control_group)` 内应保持实际时间先后顺序。按当前作物变化划分连续阶段；非蔬菜的 `sowdur` 回退也开启新季。序列 ID 为 `(Publication, control_group, phase_id)`。
2. `rice → fallow → rice` 形成三个阶段，避免每日插值跨越休耕段。同一天的重复通量观测全部保留，共享当天预测；如这些观测的驱动变量冲突，要求先整理数据。
3. `sowdur` 使用原表的时间参考，不擅自把“首个观测日”当作“播种日”。不额外猜测播种/收获日期，预测范围也不会超出输入覆盖区间。
4. 默认按 `Publication` 分组，再把组分给训练、验证、测试；相关处理及轮作阶段保持在一起。`--group-by treatment` 可按 `(Publication, control_group)` 划分，但不能证明不同处理来自不同地块，外推评价优先使用文献分组。
5. 划分在阶段筛选之前完成，hybrid 两个分支共享划分。小数据集的实际比例受组数取整影响；某个测试子集可能没有休耕样本，此时 RF 测试指标为 `null`，不能声称验证过休耕期泛化。
6. 编码器及 scaler 只拟合训练观测。每日驱动中温度/土温/WFPS 线性插值，缺测降水暂按 0，管理变量按事件及前向填充重建；施肥时间由 `sowdur - ferdur` 推得，不把每个正施肥量的观测日当作施肥日。
7. 非观测日不制造监督标签；原始每个观测通过索引映射到网络输出，包含同日重复观测。padding 和无标签位置不参与损失。
8. 通量使用 Symlog + StandardScaler；降水、分次施氮量、距施肥时间使用 log1p + StandardScaler，其他数值标准化。评估始终逆变换到原单位。
9. 验证损失决定早停和最佳 epoch，测试集不用于选择最佳划分。报告 R²、RMSE、MAE、Bias 和观测数；不再报告对接近零通量不稳定的 MRE。

每日驱动的插值和事件回推是回顾性重建，不能称为只使用历史观测的实时预报。缺测降水假设和缺乏事件日期的数据仍需后续改善。

## 输出与版本

```text
outputs/rotation-42/
  summary.json                 # 每个种子的指标及汇总，不挑选最高测试 R²
  data/data_report.json        # 来源哈希、有效样本数、标签冲突
  data/rejected_rows.csv       # 原始行号及排除原因
  split_42/
    metadata.json              # hybrid 路由与特征合同
    split.json                 # 每条序列/观测的训练、验证、测试归属
    metrics.json
    tables/{train,val,test}_predictions.csv
    figs/
    fallow/                    # model.pkl、metadata.json、指标和表格
    growing/                   # best_model.pt、processor.pkl、metadata.json
```

单独训练 RF/LSTM 时，模型文件直接位于 `split_*` 下。整个 `split_*` 目录可独立移动，推理不依赖父目录名、默认训练数据或全局 `preprocessor/encoders.pkl`。CSV 推理直接预测输入数据，不再根据 seed 重新划分数据。单分支预测只输出其训练阶段（由 metadata 指定）；hybrid 输出两阶段。预测报告记录被另一阶段筛除的数量。

新版本的 `.pkl` 数据和模型使用 `schema_version=2`。旧 `CEC/TN` 模型及旧无 schema 的预处理文件不能与新特征混用；原文件不会被覆盖。需要旧模型复现时使用原分支及原环境；新流程从 CSV 重新训练。旧的 `--plot`、`--shap-seed` 接口和依赖旧布局的 shell 脚本不用于新模型。

保留真实观测散点图、损失曲线、最长测试序列图、RF impurity importance。此前 RNN SHAP 包装器未实际传入扰动特征，相关结果不可沿用；本版不再自动生成这类无效解释结果。可靠的时序归因另行实现，不影响训练和预测。

## 栅格推理

新模型需要显式 `features.json`，不能沿用只含 CEC/TN、没有前茬信息的旧栅格目录约定。它将每个输入特征映射到常数或 GeoTIFF。栅格须具有相同网格；单波段代表静态值，多波段代表每日值。使用真实逐日管理数据，不能把季总施氮量冒充每次施肥量。

```json
{
  "n_days": 365,
  "features": {
    "Clay": {"path": "CLAY.tif"},
    "BD": {"path": "BD.tif"},
    "pH": {"path": "PH.tif"},
    "SOC": {"path": "SOC.tif"},
    "C/N": {"path": "CN.tif"},
    "Temp": {"path": "T.tif"},
    "Prec": {"path": "P.tif"},
    "ST": {"path": "ST.tif"},
    "WFPS": {"path": "WFPS.tif"},
    "Split N amount": {"path": "split_n.tif"},
    "Total N amount": {"path": "total_n.tif"},
    "ferdur": {"path": "ferdur.tif"},
    "sowdur": {"path": "sowdur.tif"},
    "crop_class": {"path": "crop.tif", "categories": {"0": "fallow", "1": "wheat", "2": "maize"}},
    "rotation crop": {"path": "rotation.tif", "categories": {"0": "unknown", "1": "wheat", "2": "maize"}},
    "fertilization_class": "U",
    "appl_class": "surface"
  }
}
```

```bash
uv run n2o-pred predict --model outputs/rotation-42/split_42 \
  --dataset path/to/features.json --output outputs/raster-predictions
```

肥料类型/方式也可以使用带分类映射的栅格。输出 `flux.tif` 和统计报告。存在缺失驱动的像素保留 NoData，不隐式把缺失当 0；单分支模型不适用的阶段也保留 NoData。代码按窗口读取输入，并将窗口内像素批量送入模型；大区域运行前仍需评估内存和性能。季次辨识仍依赖当前作物及 sowdur，单作物类别跨多个同名季时应提供可靠的 sowdur 重置。

## 代码组织

- `schema.py`：特征定义与作物别名。
- `preprocessing.py`：CSV 校验、连续阶段划分、数据报告。
- `features.py`：训练集编码与缩放。
- `dataset.py`：每日驱动和原始观测索引、张量组装。
- `rnn.py` / `rf.py`：模型。
- `trainer.py`：共用训练与推理循环。
- `experiment.py`：分组实验、分支路由、模型保存。
- `predict.py` / `raster.py`：新数据和栅格预测。
- `evaluation.py` / `compare.py`：评价、图表、严格同样本对照。

更具体的数据检查和迁移说明见 `docs/rotation-crop-refactor.md`。历史研究计划仅代表旧设计，不是当前代码参数的依据。
