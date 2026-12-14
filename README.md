# QEvasion 与 QNLI 问答分类实验

比较政治访谈的回答清晰度分类与候选句的答案包含判断，并在 QNLI 上检验标注比例对模型表现的影响。

## 主要结果

| 任务 | 方法 | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: |
| QEvasion | 单词加双词 TF-IDF + 逻辑回归 | 0.5584 | 0.4266 |
| QEvasion | MiniLM + 交互与表面特征 | 0.5552 | 0.4757 |
| QNLI | 直接迁移 | 0.5016 | 0.3503 |
| QNLI | 目标域重训 | 0.5984 | 0.5982 |
| QNLI | 重训加词集重叠特征 | 0.7489 | 0.7485 |

在 QNLI 验证集上，重叠特征模型使用 10%、30%、100% 训练数据时的 Macro-F1 分别为 0.7516、0.7553、0.7485。前两档使用种子 42、43、44 分层抽样并取均值，全量训练一次。

## 复现

在项目根目录使用 Python 3.12 的独立环境。仓库不包含原始数据和模型权重。下载脚本会根据 sources.json 中记录的版本和 SHA-256 校验文件。

    python -m pip install -r requirements.txt
    python fetch.py
    python experiment.py results
    python efficiency.py
    python verify_results.py

可另运行 python plots.py 绘制分布图，运行 python cases.py 检查误判。Windows 下如使用项目内的 .venv 环境，可在 VS Code 中按 Ctrl+Shift+B 运行扩展实验。

## 结果文件

- results/ 保存原任务与迁移评测的指标、混淆矩阵、日志与逐条预测。run1/ 为首次运行的对照结果。
- checked_results/ 保存扩展实验的抽样行号、指标、预测及汇总。重新运行扩展实验时写入 efficiency/，核验脚本优先检查新结果。
- 预测文件 id 从零开始。QEvasion 中 0、1、2 依次表示明确回答、模糊回答、明确不回答。QNLI 中 0 表示包含答案，1 表示不包含答案。p0、p1、p2 为对应概率。

## 数据和模型

[QEvasion](https://huggingface.co/datasets/ailsntua/QEvasion) · [GLUE QNLI](https://huggingface.co/datasets/nyu-mll/glue/viewer/qnli) · [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
