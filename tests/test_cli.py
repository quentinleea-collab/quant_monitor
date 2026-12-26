"""Regression coverage for the public entry point."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import main as cli
from market_analyzer import commands
from support_backtest import workflow
from support_backtest.data_loader import DataLoader


class HelpTests(unittest.TestCase):
    def test_help_without_site_packages_from_another_directory(self):
        topics = ("backtest", "support", "train", "scan", "report", "entry", "exit", "regime", "test")
        with tempfile.TemporaryDirectory() as tmp:
            def invoke(*args):
                return subprocess.run(
                    [sys.executable, "-S", str(ROOT / "main.py"), *args], cwd=tmp,
                    encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                    capture_output=True, check=True,
                ).stdout

            overview = invoke()
            self.assertEqual(overview, invoke("--help"))
            self.assertEqual(overview, invoke("help"))
            for topic in topics:
                with self.subTest(topic=topic):
                    self.assertIn(topic, overview)
                    detail = invoke(topic, "--help")
                    self.assertEqual(detail, invoke("help", topic))
                    self.assertIn(f"python main.py {topic} ", detail)
                    self.assertIn("示例", detail)

    def test_invalid_input_exits_before_loading_data(self):
        for args in (["unknown"], ["help", "unknown"], ["backtest", "--optimize"],
                     ["train", "--start", "20250230"], ["support", "--symbol", "588170,"],
                     ["support", "--top", "0"],
                     ["backtest", "--start", "20250301", "--end", "20250228"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), \
                 self.assertRaises(SystemExit) as exc:
                cli.main(args)
            self.assertEqual(exc.exception.code, 2)


class DispatchTests(unittest.TestCase):
    def test_market_routes_and_symbol_formats(self):
        for name in ("train", "scan", "report", "entry", "exit", "regime", "backtest"):
            with self.subTest(name=name), patch.object(commands, f"cmd_{name}") as run:
                cli.main([name, "--symbols", "000001,159915", "588170"])
                args, cfg = run.call_args.args
                self.assertEqual(args.symbols, ["000001", "159915", "588170"])
                self.assertEqual(Path(cfg.model_dir).parent, ROOT / "skills/quant-monitor/market_analyzer")

    def test_backtest_defaults_and_legacy_switches(self):
        parser, _ = cli.build_parser()
        self.assertEqual(parser.parse_args(["entry"]).stop_loss, 3)
        defaults = parser.parse_args(["backtest"])
        self.assertEqual(defaults.stop_loss, 0)
        self.assertEqual(defaults.symbols, ["000001", "399001", "399006", "159915"])
        self.assertEqual(parser.parse_args(["support"]).symbols, ["588170"])
        old = parser.parse_args(["backtest", "--stop_loss", "3", "--take_profit", "4",
                                 "--entry_threshold", "65", "--max_hold", "8", "--atr_multiple", "1.5"])
        new = parser.parse_args(["backtest", "--stop-loss", "3", "--take-profit", "4",
                                 "--entry-threshold", "65", "--max-hold", "8", "--atr-multiple", "1.5"])
        self.assertEqual(old, new)

    def test_scan_prints_available_horizons_and_reports_failed_symbols(self):
        match = dict(start_date="2025-01-01", end_date="2025-01-10", similarity=82,
                     fwd_3d=1.5, fwd_5d=None, fwd_10d=None)
        good = dict(symbol="159915", name="ETF", bottom_prob=50, tp_win_prob=20, sl_loss_prob=30,
                    final_profit_prob=45, trend_state="横盘", recommendation="观察",
                    similar_periods=[match] * 3)
        bad = dict(symbol="588170", name="ETF", bottom_prob=None,
                   trend_state="数据错误", recommendation="行情为空")
        output = io.StringIO()
        with patch.object(commands.DailyScanner, "scan", return_value=pd.DataFrame([good, bad])), \
             contextlib.redirect_stdout(output), self.assertRaisesRegex(RuntimeError, "588170"):
            cli.main(["scan", "--symbol", "159915", "588170"])
        self.assertIn("3日:+1.5%", output.getvalue())
        self.assertIn("5日:N/A", output.getvalue())
        self.assertIn("行情为空", output.getvalue())

    def test_support_dispatches_each_symbol_and_keeps_leading_zeros(self):
        with patch.object(workflow, "run") as run:
            cli.main(["support", "--symbol", "000001,588170", "--no-excel"])
        self.assertEqual([c.args[1] for c in run.call_args_list], ["000001", "588170"])
        self.assertTrue(run.call_args.args[0].no_excel)

    def test_support_writes_excel_with_local_bars(self):
        closes = 10 + np.sin(np.arange(80) / 4)
        daily = pd.DataFrame({"date": pd.bdate_range("2025-01-01", periods=len(closes)),
                              "open": closes, "high": closes + .2, "low": closes - .2,
                              "close": closes, "volume": 1000, "amount": 10000})
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(DataLoader, "fetch_daily", return_value=daily) as fetch, \
             patch.object(DataLoader, "fetch_minute", return_value=None), \
             contextlib.redirect_stdout(io.StringIO()):
            cli.main(["support", "--symbol", "588170", "--start", "20250101", "--end", "20250501",
                      "--top", "3", "--no-charts", "--output", tmp])
            fetch.assert_called_once_with("588170", "20250101", "20250501")
            reports = list(Path(tmp).glob("588170_*.xlsx"))
            self.assertEqual(len(reports), 1)
            self.assertFalse(list(Path(tmp).glob("*.png")))
            with pd.ExcelFile(reports[0]) as workbook:
                self.assertIn("Touch Events", workbook.sheet_names)
                self.assertGreater(len(workbook.parse("Touch Events")), 0)
