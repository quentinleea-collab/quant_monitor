import sys
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1] / 'skills' / 'quant-monitor'
sys.path[:0] = [str(ROOT/'market_analyzer'), str(ROOT/'support_backtest')]
from trading_simulator import TradingSimulator
from model_trainer import ModelTrainer
from ma_config import MarketAnalyzerConfig
from data_loader import DataLoader, _market_prefix
from feature_engineer import FeatureEngineer
from support_detectors.prior_low import PriorLowSupport
from support_detectors.trend_line import TrendLineSupport


class IntegrityTests(unittest.TestCase):
    def test_network_failure_stops(self):
        with patch.object(DataLoader, '_fetch_json', side_effect=RuntimeError('offline')):
            with self.assertRaises(RuntimeError):
                FeatureEngineer().build_features('159915', '20200101', '20260101')

    def test_empty_response_stops(self):
        with patch.object(DataLoader, '_fetch_json', return_value={}):
            with self.assertRaises(RuntimeError):
                DataLoader().fetch_daily('159915', '20200101', '20260101')

    def test_exchange(self):
        self.assertEqual(_market_prefix('000858'), 'sz')
        self.assertEqual(_market_prefix('000001'), 'sh')

    def test_next_close_costs_lots_and_open_equity(self):
        r = TradingSimulator(capital=10000, position_pct=1, stop_loss=.5,
                             take_profit=2, trail_stop=.9).run([10, 11, 9], [100, 0, 0])
        self.assertEqual(r['open_position']['entry_idx'], 1)
        self.assertEqual(r['open_position']['shares'] % 100, 0)
        self.assertLess(r['total_return'], 0)
        self.assertGreater(r['max_drawdown'], 0)
        self.assertEqual(r['total_trades'], 0)

    def test_exit_is_next_close_and_no_same_bar_reentry(self):
        r = TradingSimulator(capital=10000, position_pct=1, stop_loss=.03,
                             fee_rate=0, slippage=0).run([10,10,9,8,8], [100]*5)
        t = r['trades'][0]
        self.assertEqual((t['entry_idx'], t['exit_idx']), (1,3))
        self.assertEqual(t['exit_price'], 8)
        self.assertEqual(r['open_position']['shares'], 0)

    def test_stop_does_not_widen(self):
        r = TradingSimulator(capital=10000, position_pct=1, trail_stop=.9).run(
            [10,10,9.7,9.6], [100,0,0,0], atr_series=[.1,.1,10,10])
        self.assertEqual(r['trades'][0]['exit_reason'], 'stop_loss')

    def test_index_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            TradingSimulator().run(pd.Series([10,11], index=[1,2]), pd.Series([90,90], index=[2,3]))

    def test_support_prefix_invariance(self):
        rng = np.random.default_rng(4)
        df = pd.DataFrame({'date': pd.date_range('20200101', periods=90),
                           'low': rng.uniform(9, 12, 90)})
        for detector in (PriorLowSupport(windows=(6,)), TrendLineSupport()):
            full = detector.detect(df)
            for size in (30, 50, 70):
                prefix = detector.detect(df.iloc[:size])
                expected = full[full.date <= df.date.iloc[size-1]]
                cols = ['date', 'support_price', 'support_type']
                pd.testing.assert_frame_equal(prefix[cols].sort_values(cols).reset_index(drop=True),
                    expected[cols].sort_values(cols).reset_index(drop=True), check_dtype=False)

    def test_walk_forward_purges_and_future_changes_do_not_change_past(self):
        cfg = MarketAnalyzerConfig(xgb_n_estimators=5, xgb_early_stopping=2)
        trainer = ModelTrainer(cfg)
        X = pd.DataFrame({'x': np.sin(np.arange(180))})
        y = pd.Series(np.arange(180) % 2, dtype=float)
        p = trainer.walk_forward_predict(X, y, min_train=60, step=30)
        self.assertTrue(p.iloc[:70].isna().all())
        y2 = y.copy(); y2.iloc[100:] = 1-y2.iloc[100:]
        p2 = trainer.walk_forward_predict(X, y2, min_train=60, step=30)
        pd.testing.assert_series_equal(p.iloc[:100], p2.iloc[:100])
        for fold in trainer.walk_forward_folds:
            self.assertGreater(int(fold['test_start']) - int(fold['train_end']), cfg.label_horizon)

class CliIntegrationTests(unittest.TestCase):
    def test_offline_backtest_exports(self):
        import tempfile
        import json
        import contextlib
        import io
        from types import SimpleNamespace
        import importlib.util
        spec = importlib.util.spec_from_file_location('market_cli', ROOT/'market_analyzer'/'main.py')
        main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(main)
        rng = np.random.default_rng(9)
        data = pd.DataFrame({'close': 10 * np.exp(np.cumsum(rng.normal(0, .02, 240))),
                             'feature': rng.normal(size=240)},
                            index=pd.bdate_range('2020-01-01', periods=240))
        args = SimpleNamespace(symbols=['TEST'], capital=60000, position=20,
            stop_loss=3, take_profit=5, entry_threshold=70, no_charts=True,
            optimize=False)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(main.FeatureEngineer, 'build_features', return_value=data), \
                 patch.object(main.cfg, 'output_dir', directory), \
                 patch.object(main.cfg, 'xgb_n_estimators', 5), \
                 patch.object(main.cfg, 'xgb_early_stopping', 2), \
                 contextlib.redirect_stdout(io.StringIO()):
                main.cmd_backtest(args)
            equity = pd.read_csv(Path(directory)/'TEST_equity.csv')
            trades = pd.read_csv(Path(directory)/'TEST_trades.csv')
            summary = json.loads((Path(directory)/'TEST_backtest.json').read_text())
            self.assertEqual(len(equity), 130)
            self.assertIn('pnl', trades.columns)
            self.assertEqual(summary['bars'], 130)
            self.assertTrue(summary['folds'])

if __name__ == '__main__':
    unittest.main()
