# 测向定位与路径规划 · 离线仿真

2026 年数学建模 B 题的独立练习。测得的方向带有误差，走到哪里再测一次，才能缩小目标的可能范围？

- [几何估计](src/geometry.py) 计算多条测向约束的交集，并用最小包围圆估计不确定范围。
- [区域覆盖](src/coverage.py) 生成候选搜索点。[规划器](src/planner.py) 只通过观测接口决策。
- [本地模拟器](src/simulator.py) 用种子生成场景。实验脚本在策略运行结束后单独读取真值做核对。

## 跑一组对照

在仓库根目录使用 Python 3.11 或更高版本。

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/experiments.py --count 1 --start-seed 20260910 --name check
```

在 `results/check/cases.json` 对照 `cleared`、`n_sources` 和 `average_time_s`。下面是该种子下的平均仿真耗时，单位为秒。每次都完成了 10 个目标。

| 场景 | adaptive | batch |
| --- | ---: | ---: |
| omni | 442.93 | 539.62 |
| mixed | 1102.62 | 1019.58 |

切换到混合场景后，两种策略的耗时排名发生反转。可用 `--count 20` 增加种子数，先检查完成率再比较耗时。场景分布和误差来自自建模拟器，结果仅用于本地策略比较，未接入官方评测。
