"""
XGBoost model trainer with multi-label support.
Trains separate models for: rebound_3pct, tp_win (hit +5% before -3%), sl_loss.
"""
import os, pickle, logging
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from typing import Optional
from .ma_config import config as default_config, MarketAnalyzerConfig

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Train XGBoost classifiers for multi-outcome bottom detection."""

    def __init__(self, cfg: Optional[MarketAnalyzerConfig] = None):
        self.cfg = cfg or default_config
        self.models: dict[str, xgb.XGBClassifier] = {}  # key: "{symbol}_{label_type}"

    def train(self, X: pd.DataFrame, y: pd.Series, symbol: str = None,
              label_type: str = "rebound_3pct") -> xgb.XGBClassifier:
        """Train one model for one label type."""
        valid = y.notna()
        X_train, y_train = X[valid], y[valid]

        pos_rate = y_train.mean()
        logger.info(f"Training {symbol}/{label_type}: {len(X_train)} samples, {pos_rate:.1%} positive")

        model = xgb.XGBClassifier(
            max_depth=self.cfg.xgb_max_depth,
            learning_rate=self.cfg.xgb_learning_rate,
            n_estimators=self.cfg.xgb_n_estimators,
            early_stopping_rounds=self.cfg.xgb_early_stopping,
            subsample=self.cfg.xgb_subsample,
            reg_lambda=self.cfg.xgb_reg_lambda,
            eval_metric='logloss', random_state=42,
        )

        # Purge labels whose forward outcomes extend into validation.
        split = int(len(X_train) * 0.8)
        end = split - self.cfg.label_horizon
        if end < 20 or len(X_train) - split < 5:
            raise ValueError("样本不足，无法进行带标签隔离的时序验证")
        model.fit(
            X_train.iloc[:end], y_train.iloc[:end],
            eval_set=[(X_train.iloc[split:], y_train.iloc[split:])],
            verbose=False,
        )
        # Validation chooses tree count; refit production model on all mature labels.
        rounds = model.best_iteration + 1
        model = xgb.XGBClassifier(
            max_depth=self.cfg.xgb_max_depth,
            learning_rate=self.cfg.xgb_learning_rate,
            n_estimators=rounds, subsample=self.cfg.xgb_subsample,
            reg_lambda=self.cfg.xgb_reg_lambda,
            eval_metric='logloss', random_state=42,
        )
        model.fit(X_train, y_train, verbose=False)

        key = f"{symbol}_{label_type}" if symbol else label_type
        self.models[key] = model

        importance = model.feature_importances_
        for idx in np.argsort(importance)[-3:][::-1]:
            logger.info(f"  {X.columns[idx]}: {importance[idx]:.4f}")

        return model

    def train_all(self, X: pd.DataFrame, labels: pd.DataFrame, symbol: str) -> dict:
        """Train models for all label types. Returns dict of models."""
        models = {}
        for col in labels.columns:
            if col in ['rebound_3pct', 'tp_win', 'sl_loss', 'final_profit']:
                m = self.train(X, labels[col], symbol, col)
                models[col] = m
        return models

    def walk_forward_predict(self, X, y, min_train=100, step=40):
        """Predict each block with labels fully observed before its first day.

        NaN warmup must be excluded from performance metrics. Never loads a cache.
        """
        if not X.index.equals(y.index) or not X.index.is_monotonic_increasing or not X.index.is_unique:
            raise ValueError("Features and labels require the same unique sorted index")
        if min_train < 20 or step < 1:
            raise ValueError("Invalid walk-forward window")
        horizon = self.cfg.label_horizon
        probabilities = pd.Series(np.nan, index=X.index, dtype=float)
        self.walk_forward_folds = []
        for start in range(min_train + horizon, len(X), step):
            end = start - horizon
            mask = y.iloc[:end].notna()
            train_x, train_y = X.iloc[:end][mask], y.iloc[:end][mask]
            if len(train_y) < min_train or train_y.nunique() < 2:
                continue
            model = self.train(train_x, train_y)
            stop = min(start + step, len(X))
            probabilities.iloc[start:stop] = model.predict_proba(X.iloc[start:stop])[:, 1]
            self.walk_forward_folds.append({
                'train_end': str(train_x.index[-1]),
                'test_start': str(X.index[start]), 'test_end': str(X.index[stop-1]),
                'train_samples': len(train_y), 'gap_bars': horizon,
            })
        return probabilities

    def evaluate(self, model, X, y, probabilities=None):
        valid = y.notna()
        if probabilities is not None:
            valid &= probabilities.notna()
        X_eval, y_eval = X[valid], y[valid]
        if len(y_eval) == 0:
            raise ValueError("没有可评估的样本外预测")
        proba = model.predict_proba(X_eval)[:, 1] if probabilities is None else probabilities[valid].to_numpy()
        results = {'num_samples': len(y_eval), 'positive_rate': float(y_eval.mean())}
        for threshold in self.cfg.score_thresholds:
            t = threshold / 100.0
            preds = (proba >= t).astype(int)
            if preds.sum() == 0:
                results[f'thresh_{threshold}'] = {'signals': 0, 'win_rate': 0}
                continue
            win_rate = y_eval[preds == 1].mean()
            results[f'thresh_{threshold}'] = {
                'signals': int(preds.sum()),
                'win_rate': round(float(win_rate), 4),
                'precision': round(float(precision_score(y_eval, preds, zero_division=0)), 4),
            }
        preds_default = (proba >= 0.5).astype(int)
        results['overall'] = {
            'accuracy': round(float(accuracy_score(y_eval, preds_default)), 3),
            'f1': round(float(f1_score(y_eval, preds_default, zero_division=0)), 3),
        }
        return results

    def predict_proba(self, X: pd.DataFrame, symbol: str, label_type: str = "rebound_3pct") -> np.ndarray:
        key = f"{symbol}_{label_type}"
        if key not in self.models:
            raise KeyError(f"Model '{key}' not trained")
        return self.models[key].predict_proba(X)[:, 1]

    def save(self, symbol: str, label_type: str = "rebound_3pct") -> str:
        os.makedirs(self.cfg.model_dir, exist_ok=True)
        key = f"{symbol}_{label_type}"
        path = os.path.join(self.cfg.model_dir, f'{key}_xgb.pkl')
        with open(path, 'wb') as f:
            pickle.dump(self.models[key], f)
        return path

    def load(self, symbol: str, label_type: str = "rebound_3pct") -> xgb.XGBClassifier:
        key = f"{symbol}_{label_type}"
        path = os.path.join(self.cfg.model_dir, f'{key}_xgb.pkl')
        with open(path, 'rb') as f:
            model = pickle.load(f)
        self.models[key] = model
        return model

    def save_all(self, symbol: str, label_types: list[str] = None):
        for lt in (label_types or ['rebound_3pct', 'tp_win', 'sl_loss', 'final_profit']):
            try:
                self.save(symbol, lt)
            except KeyError:
                pass
