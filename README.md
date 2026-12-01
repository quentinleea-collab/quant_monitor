# Quant Monitor

用同一个入口研究 A 股和 ETF。要看一套交易规则的历史盈亏，选 `backtest`。要看价格触及均线、前低等支撑后有多少次反弹，选 `support`。

```powershell
python main.py --help
python main.py backtest --help
python main.py support --help
```

直接运行 `python main.py` 会显示总览。每个命令的 `--help` 都有中文说明、选项和可复制的例子。`python main.py help backtest` 也能查看交易回测的帮助。只看帮助时，有 Python 即可。

## 首次运行

在包含 `main.py` 和 `requirements.txt` 的仓库根目录运行。以下 PowerShell 示例假设仓库位于 `C:\stock\quant_monitor`，使用 Python 3.12。

```powershell
cd C:\stock\quant_monitor
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py test -v
```

测试使用本地构造的数据。跑行情分析时需要联网。如果已激活虚拟环境，可直接使用下面示例里的 `python`。也可以一直使用 `.\.venv\Scripts\python.exe`。

## 按目的选择命令

| 想做什么 | 在仓库根目录运行 |
| --- | --- |
| 模拟账户交易，查看收益、回撤、逐笔成交 | `python main.py backtest --symbol 159915` |
| 统计多种支撑位的触及次数和反弹率 | `python main.py support --symbol 588170` |
| 训练并保存某个标的的底部信号模型 | `python main.py train --symbol 159915` |
| 对最新行情打分，查看信号贡献 | `python main.py scan --symbol 159915` |
| 一次完成训练和扫描 | `python main.py report --symbol 159915` |
| 查看当前买点评分、支撑位和风险 | `python main.py entry --symbol 588170` |
| 比较不同行情阶段的退出策略 | `python main.py exit --symbol 159915` |
| 查看当前趋势、趋势预测和顶部信号 | `python main.py regime --symbol 159915` |
| 检查安装和回归用例 | `python main.py test -v` |

`--symbol` 和 `--symbols` 都接受六位代码，并保留前导零。多只标的可以写成 `--symbol 159915 588170` 或 `--symbol 159915,588170`。每个标的独立计算。市场分析默认使用 `000001 399001 399006 159915`，其中 `000001` 在本项目中约定为上证指数。支撑位统计默认使用 `588170`。

## 交易回测

直接运行 `backtest`，程序会按时间滚动训练并用后续行情验证。下面用 6 万元本金、20% 建仓比例和 3% 固定止损举例。参数是复现实验的输入。

```powershell
python main.py backtest --symbol 159915 --capital 60000 --position 20 --stop-loss 3 --take-profit 5 --fee-rate 0.0003 --slippage 0.0005 --no-charts --output results/run1
```

- `--position 20`、`--stop-loss 3`、`--take-profit 5` 用百分数。费率和滑点用小数，分别对买卖两侧计入。
- 单独运行 `backtest` 时，止损默认随收盘价波动幅度计算。历史命令 `entry --with-backtest` 会先输出当前买点评分，再运行同一套底部信号回测，保留原来的 3% 固定止损默认值。比较两种调用的结果时，可以显式给出相同的 `--stop-loss`。
- 日线收盘形成指令，下一根日线收盘模拟成交。交易胜率只统计已平仓交易，净值和最大回撤包含期末持仓市值。账户回测尚未覆盖涨跌停、停牌、个股印花税和最低佣金。扫描分数未经独立概率校准。
- `--start`、`--end` 使用 `YYYYMMDD`。当前日线接口最多请求最近 500 根，程序再按日期筛选。以导出文件的实际起止日和根数为准。

成功运行后，在 `--output` 指定的目录中按标的查找结果。

| 文件 | 能查到什么 |
| --- | --- |
| `<代码>_trades.csv` | 每笔成交的价格、数量、净收益、持有时间和退出原因 |
| `<代码>_equity.csv` | 每日收盘、样本外分数和账户净值，行序号对应成交索引 |
| `<代码>_backtest.json` | 汇总指标、期末持仓、参数、数据区间和各段训练及预测日期 |
| `<代码>_equity_<日期>.png` | 带交易标记的净值曲线，可用 `--no-charts` 跳过 |

默认目录为 `skills/quant-monitor/market_analyzer/market_analyzer_results/`。同一目录下的同名结果会覆盖，比较参数时可分别指定 `--output results/run1`、`--output results/run2`。

## 支撑位、扫描和模型

```powershell
python main.py support --symbol 588170 512760 --top 20 --output results/support
python main.py train --symbol 159915 588170
python main.py scan --symbol 159915 588170
```

`support` 逐个标的检测均线、布林带下轨、前低、箱体、趋势线、成交密集区及整数关口。Excel 的 `Touch Events` 表可逐条检查触及事件，`--top` 控制摘要表列出的数量。默认输出到 `skills/quant-monitor/support_backtest/support_backtest_results/`，支持 `--no-excel` 和 `--no-charts`。两个回测命令显式指定的相对输出路径都从启动命令的目录解析。

模型保存在 `skills/quant-monitor/market_analyzer/market_analyzer_models/`。从根目录或用绝对路径启动时都能找到原有模型。`train` 和 `report` 会更新指定标的的模型，`scan` 在缺少模型时会尝试训练，`backtest` 始终按历史时点重新训练。

## 从旧版迁移

以前在 `market_analyzer` 目录运行的七个子命令保留原名，回到仓库根目录执行即可。以往在 `support_backtest` 目录运行的 `python main.py --symbol 588170`，现在写成 `python main.py support --symbol 588170`。原有的 `--stop_loss`、`--take_profit` 等下划线参数仍可使用。

旧文档提到的 `quant_v3` 和 `etf_trend_pullback` 仅在旧版本中留有说明，当前仓库缺少这两个模块的可执行实现。已发现的回测偏差、第一轮修复范围和研究边界记录在[回测审查记录](BACKTEST_REVIEW.md)。
