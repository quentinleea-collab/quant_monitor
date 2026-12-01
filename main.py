"""Quant Monitor 的命令行入口。"""
import argparse
from dataclasses import replace
from datetime import date, datetime
import logging
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "skills" / "quant-monitor"))

# Only the configuration modules (standard library) are needed to show help.
from market_analyzer.ma_config import config as market_config
from support_backtest.config import config as support_config


def trading_date(value):
    try:
        if not re.fullmatch(r"[0-9]{8}", value):
            raise ValueError
        datetime.strptime(value, "%Y%m%d")
    except ValueError:
        raise argparse.ArgumentTypeError("请输入有效日期，例如 20250131") from None
    return value


def add_dates(parser):
    parser.add_argument("--start", type=trading_date, default=market_config.start_date,
                        metavar="YYYYMMDD", help="起始日期，默认 %(default)s")
    parser.add_argument("--end", type=trading_date, default=date.today().strftime("%Y%m%d"),
                        metavar="YYYYMMDD", help="结束日期，默认今天")


def add_backtest_options(group, default_stop):
    group.add_argument("--capital", type=float, default=60000, help="初始资金（元），默认 %(default)s")
    group.add_argument("--position", type=float, default=20, help="每笔建仓占资金的百分比，默认 %(default)s")
    group.add_argument("--stop-loss", "--stop_loss", type=float, default=default_stop,
                       help="固定止损百分比，填 3 表示 3%%，填 0 按收盘波动自适应，默认 %(default)s")
    group.add_argument("--take-profit", "--take_profit", type=float, default=5,
                       help="止盈百分比，默认 %(default)s")
    group.add_argument("--max-hold", "--max_hold", type=int, default=10,
                       help="触发退出的持有交易日数，默认 %(default)s")
    group.add_argument("--atr-multiple", "--atr_multiple", type=float, default=2.0,
                       help="自适应止损的收盘波动倍数，默认 %(default)s")
    group.add_argument("--entry-threshold", "--entry_threshold", type=float, default=70,
                       help="入场模型分数阈值（0 到 100），默认 %(default)s")
    group.add_argument("--fee-rate", type=float, default=0.0003, help="单边费率，默认 %(default)s（万三）")
    group.add_argument("--slippage", type=float, default=0.0005, help="单边滑点，默认 %(default)s（万五）")
    group.add_argument("--output", metavar="目录",
                       help="成交 CSV、净值 CSV、参数与指标 JSON 的目录，默认 skills/quant-monitor/market_analyzer/market_analyzer_results")
    group.add_argument("--no-charts", action="store_true", help="跳过净值图，仍保存 CSV 和 JSON")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python main.py", description="Quant Monitor · A 股与 ETF 量化研究",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("从仓库根目录运行\n"
                "  python main.py backtest --symbol 159915 --no-charts   # 模拟账户盈亏\n"
                "  python main.py support --symbol 588170                # 统计支撑位反弹\n"
                "  python main.py backtest --help                        # 查参数、默认值和示例\n"
                "  python main.py test                                   # 离线自测\n"
                "首次运行分析请先安装依赖：python -m pip install -r requirements.txt"),
    )
    subs = parser.add_subparsers(dest="command", title="可用命令", metavar="命令")

    def add(name, summary, example, *, details="", symbols=None):
        page = subs.add_parser(
            name, help=summary, description=summary + ("。" + details if details else ""),
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog="示例\n  python main.py " + name + " " + example,
        )
        defaults = market_config.symbols if symbols is None else symbols
        page.add_argument("--symbol", "--symbols", dest="symbols", nargs="+", default=defaults,
                          metavar="代码", help=f"六位代码，可用空格或逗号分隔，默认 {' '.join(defaults)}")
        page.add_argument("-v", "--verbose", action="store_true", help="显示调试日志")
        return page

    backtest = add("backtest", "滚动样本外交易回测，查看收益、回撤和逐笔成交",
                   "--symbol 159915 --capital 60000 --stop-loss 3 --no-charts",
                   details="直接使用历史行情滚动训练。收盘产生信号，下一交易日收盘模拟成交。")
    add_dates(backtest)
    add_backtest_options(backtest, default_stop=0)
    backtest.add_argument("--optimize", action="store_true", help="旧参数，已停用全样本寻优")

    support = add("support", "统计价格触及不同支撑位后的反弹，生成 Excel 和图表",
                  "--symbol 588170 512760 --top 20 --output results",
                  details="每个代码独立统计触及事件及后续表现。", symbols=[support_config.symbol])
    add_dates(support)
    support.add_argument("--top", type=int, default=support_config.top_n_supports,
                         help="Excel 摘要最多列出的支撑类型数，默认 %(default)s")
    support.add_argument("--output", metavar="目录",
                         help="Excel 和图表目录，默认 skills/quant-monitor/support_backtest/support_backtest_results")
    support.add_argument("--no-excel", action="store_true", help="跳过 Excel 导出")
    support.add_argument("--no-charts", action="store_true", help="跳过图表")

    train = add("train", "训练并保存指定标的的底部信号模型",
                "--symbol 159915 588170 --start 20250101",
                details="同一代码再次训练会更新已有模型。")
    add_dates(train)
    add("scan", "扫描最新行情并解释底部信号", "--symbol 159915",
        details="读取已保存的模型，缺少时尝试训练。")
    add("report", "依次训练并扫描相同标的", "--symbol 159915 588170",
        details="会更新相应标的的模型并输出本次扫描结果。")
    entry = add("entry", "分析当前买点评分、支撑和风险", "--symbol 159915 --with-backtest",
                details="可附带运行底部信号的账户回测。两种评分的口径详见下方参数。")
    entry.add_argument("--with-backtest", action="store_true",
                       help="同时回测 backtest 的底部模型分数，买点评分仅用于当前分析")
    add_backtest_options(entry.add_argument_group("附带回测参数（配合 --with-backtest）"), default_stop=3)
    add("exit", "按行情阶段比较退出策略", "--symbol 159915")
    add("regime", "查看当前趋势、未来趋势和顶部信号", "--symbol 159915",
        details="缺少趋势或顶部模型时会尝试训练。")

    test = subs.add_parser("test", help="运行离线回归测试", description="使用本地测试数据运行回归测试。",
                           epilog="示例 · python main.py test -v")
    test.add_argument("-v", "--verbose", action="store_true", help="列出每个测试用例")
    help_page = subs.add_parser("help", help="查看总览或某个命令的帮助",
                                epilog="示例 · python main.py help backtest")
    help_page.add_argument("topic", nargs="?", choices=list(subs.choices), metavar="命令",
                           help="例如 backtest 或 support，省略时显示总览")
    return parser, subs.choices


def main(argv=None):
    parser, pages = build_parser()
    args = parser.parse_args(argv)
    if args.command in (None, "help"):
        pages.get(getattr(args, "topic", None), parser).print_help()
        return 0
    if args.command == "test":
        import unittest

        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
        result = unittest.TextTestRunner(verbosity=2 if args.verbose else 1).run(suite)
        return 0 if result.wasSuccessful() else 1

    page = pages[args.command]
    symbols = [symbol for value in args.symbols for symbol in value.split(",")]
    if any(not re.fullmatch(r"[0-9]{6}", symbol) for symbol in symbols):
        page.error("--symbol 需要六位代码，例如 --symbol 159915 588170")
    args.symbols = symbols
    if hasattr(args, "start") and args.start > args.end:
        page.error("--start 不能晚于 --end")
    if args.command == "support" and args.top < 1:
        page.error("--top 需要正整数")
    if getattr(args, "optimize", False):
        page.error("已停用全样本寻优，待实现独立验证期后再开放")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
    if args.command == "support":
        from support_backtest.workflow import run

        for symbol in symbols:
            run(args, symbol)
    else:
        from market_analyzer import commands

        cfg = replace(market_config, start_date=getattr(args, "start", market_config.start_date),
                      end_date=getattr(args, "end", market_config.end_date),
                      output_dir=getattr(args, "output", None) or market_config.output_dir)
        getattr(commands, "cmd_" + args.command)(args, cfg)
    return 0


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    try:
        sys.exit(main())
    except ModuleNotFoundError as exc:
        sys.exit(f"无法加载 {exc.name}。请在仓库根目录运行 python -m pip install -r requirements.txt")
    except (RuntimeError, ValueError, OSError) as exc:
        sys.exit(f"运行失败 · {exc}")
