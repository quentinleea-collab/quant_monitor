"""Close-only research simulator; orders execute at the NEXT close.

This is not an intraday stop or limit-up/down execution model. Costs are per side.
"""
import numpy as np
import pandas as pd


class TradingSimulator:
    def __init__(self, capital=60000, position_pct=0.20, stop_loss=None,
                 take_profit=0.05, max_hold=10, trail_stop=0.03,
                 fee_rate=0.0003, slippage=0.0005, lot_size=100):
        values = [capital, position_pct, take_profit, trail_stop, fee_rate, slippage]
        if not np.isfinite(values).all() or capital <= 0 or not 0 < position_pct <= 1:
            raise ValueError('Invalid capital or position')
        if max_hold < 1 or lot_size < 1 or int(lot_size) != lot_size:
            raise ValueError('Invalid holding period or lot size')
        if not 0 <= fee_rate < 1 or not 0 <= slippage < 1:
            raise ValueError('Invalid costs')
        if take_profit <= 0 or not 0 < trail_stop < 1:
            raise ValueError('Invalid take profit or trailing stop')
        if stop_loss is not None and (not np.isfinite(stop_loss) or not 0 < stop_loss < 1):
            raise ValueError('Invalid stop loss')
        self.capital, self.position_pct = capital, position_pct
        self.stop_loss, self.take_profit = stop_loss, take_profit
        self.max_hold, self.trail_stop = max_hold, trail_stop
        self.fee_rate, self.slippage, self.lot_size = fee_rate, slippage, lot_size

    def run(self, close, bottom_prob, entry_threshold=70, atr_series=None, atr_multiple=2.0):
        if isinstance(close, pd.Series):
            for other in (bottom_prob, atr_series):
                if isinstance(other, pd.Series) and not close.index.equals(other.index):
                    raise ValueError('Price, probability and ATR indexes must match')
        prices, prob = np.asarray(close, float), np.asarray(bottom_prob, float)
        n = len(prices)
        if not n or len(prob) != n or not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError('Require aligned, nonempty, positive prices')
        if not np.isfinite(atr_multiple) or atr_multiple <= 0:
            raise ValueError('Invalid ATR multiple')
        if atr_series is None:
            # Close-only volatility proxy, NOT OHLC ATR. Causal, no backfill.
            atr = pd.Series(prices).diff().abs().rolling(14).mean().to_numpy()
        else:
            atr = np.asarray(atr_series, float)
            if len(atr) != n:
                raise ValueError('ATR length mismatch')
        cash, shares = float(self.capital), 0
        entry_price = entry_cost = peak = entry_stop = 0.0
        entry_idx = -1
        pending = None
        trades, equity = [], np.zeros(n)
        for i, price in enumerate(prices):
            sold = False
            if pending is not None:
                action, value = pending
                pending = None
                if action == 'buy':
                    fill = price * (1 + self.slippage)
                    budget = cash * self.position_pct
                    shares = int(budget / (fill * (1 + self.fee_rate)) / self.lot_size) * self.lot_size
                    if shares:
                        entry_price, entry_idx, peak = fill, i, price
                        entry_cost = shares * fill * (1 + self.fee_rate)
                        cash -= entry_cost
                        entry_stop = fill * (1 - self.stop_loss) if self.stop_loss is not None else fill - atr_multiple * value
                elif shares:
                    fill = price * (1 - self.slippage)
                    proceeds = shares * fill * (1 - self.fee_rate)
                    pnl = proceeds - entry_cost
                    trades.append(dict(entry_idx=entry_idx, exit_idx=i,
                        entry_price=entry_price, exit_price=fill, pnl=pnl,
                        pnl_pct=pnl / entry_cost * 100, exit_reason=value,
                        days_held=i-entry_idx, shares=shares))
                    cash += proceeds
                    shares, sold = 0, True
            if shares:
                peak = max(peak, price)
                reason = None
                if price <= entry_stop:
                    reason = 'stop_loss'
                elif price >= entry_price * (1 + self.take_profit):
                    reason = 'take_profit'
                elif i - entry_idx >= self.max_hold:
                    reason = 'max_hold'
                elif price <= peak * (1 - self.trail_stop):
                    reason = 'trail_stop'
                if reason:
                    pending = ('sell', reason)
            elif not sold and np.isfinite(prob[i]) and prob[i] >= entry_threshold:
                if self.stop_loss is not None or (np.isfinite(atr[i]) and atr[i] > 0):
                    pending = ('buy', atr[i])
            equity[i] = cash + shares * price
        result = self._compute_metrics(trades, equity, prices, self.capital)
        result['open_position'] = dict(shares=shares, entry_idx=entry_idx if shares else None,
                                      market_value=shares * prices[-1])
        result['execution_model'] = 'next_close; close-only stops; no limit/suspension model'
        return result

    def _compute_metrics(self, trades, equity, close, capital):
        returns = [t['pnl_pct'] for t in trades]
        consecutive = maximum = 0
        for t in trades:
            consecutive = consecutive + 1 if t['pnl'] <= 0 else 0
            maximum = max(maximum, consecutive)
        curve = np.r_[capital, equity]
        peak = np.maximum.accumulate(curve)
        daily = np.diff(curve) / curve[:-1]
        total = equity[-1] / capital - 1
        return dict(total_trades=len(trades),
            win_rate=round(100 * sum(r > 0 for r in returns) / len(returns), 2) if returns else 0,
            total_return=round(total * 100, 3),
            annual_return=round(((1 + total) ** (252 / len(equity)) - 1) * 100, 3),
            max_drawdown=round(float(-np.min((curve - peak) / peak)) * 100, 3),
            avg_return=round(float(np.mean(returns)), 3) if returns else 0,
            consecutive_losses=maximum,
            sharpe_ratio=round(float(np.sqrt(252) * daily.mean() / daily.std()), 3) if daily.std() > 0 else 0,
            equity_curve=equity, trades=trades)
