"""
ReturnPredictor Module
Advanced ML Pipeline for Return Prediction using XGBoost.
See 'price_predictor_mentorship.txt' for design decisions and theory.
"""

import pandas as pd
import numpy as np
import os
import sys
import warnings
from typing import Tuple, Dict, Optional, Any

# Suppress common warnings for clean output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Ensure project root is on path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features.feature_pipeline import FeaturePipeline

# --- ML Libraries ---
# XGBoost: Gradient Boosted Decision Trees (the workhorse of quant finance)
from xgboost import XGBClassifier

# Scikit-learn: Evaluation metrics & preprocessing
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import StandardScaler

# Joblib: Model persistence (save/load trained models)
import joblib


class ReturnPredictor:
    """
    An advanced ML pipeline for predicting next-period return direction.

    Pipeline Flow:
        1. prepare_data()       → Create features + target variable
        2. walk_forward_split() → Time-aware train/test split
        3. train()              → Fit XGBoost on training data
        4. evaluate()           → Compute accuracy, Sharpe, classification report
        5. predict()            → Generate signals on new data
        6. save_model()         → Persist model to disk

    The entire pipeline respects temporal ordering to prevent lookahead bias.
    """

    # --- Feature columns from our FeaturePipeline (Pro Upgrade) ---
    FEATURE_COLUMNS = [
        'ma_crossover_zscore',
        'volatility_zscore',
        'atr_zscore',
        'rsi_zscore',
        'momentum_zscore',
        'log_ret_1_zscore',
        'log_ret_3_zscore',
        'log_ret_5_zscore',
        'acceleration_zscore',
        'vol_ratio_zscore',
        'upper_wick_zscore',
        'lower_wick_zscore',
    ]

    # --- Target column ---
    TARGET_COLUMN = 'target'

    def __init__(self, **xgb_params):
        """
        Initialize the predictor with optional XGBoost hyperparameters.

        Default params are tuned for financial data:
          - max_depth=4:        Shallow trees prevent overfitting on noise
          - n_estimators=200:   Enough trees for good ensemble, not too many
          - learning_rate=0.05: Small steps = more robust convergence
          - subsample=0.8:      Random sampling adds regularization
          - colsample_bytree=0.8: Feature sampling adds diversity
          - reg_alpha=0.1:      L1 regularization for feature selection
          - reg_lambda=1.0:     L2 regularization prevents extreme weights
          - scale_pos_weight=1: Balanced classes (adjustable for imbalance)
        """
        self.feature_pipeline = FeaturePipeline()
        self.scaler = StandardScaler()

        # Default XGBoost hyperparameters (finance-tuned)
        default_params = {
            'n_estimators': 200,
            'max_depth': 4,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'scale_pos_weight': 1.0,
            'objective': 'binary:logistic',
            'eval_metric': 'logloss',
            'random_state': 42,
            'use_label_encoder': False,
            'verbosity': 0,
        }
        # Allow overriding defaults
        default_params.update(xgb_params)
        self.model = XGBClassifier(**default_params)

        # Internal state
        self.is_trained = False
        self.training_metrics: Dict[str, float] = {}
        self.feature_importance: Optional[pd.DataFrame] = None

    # =========================================================================
    # STEP 1: DATA PREPARATION
    # =========================================================================
    def prepare_data(self, raw_df: pd.DataFrame, forward_returns_period: int = 1) -> pd.DataFrame:
        """
        Transform raw OHLCV data into model-ready feature matrix with target.

        Process:
            1. Run FeaturePipeline to generate z-scored technical indicators
            2. Create target variable: next-period return direction
               - target = 1 if next-period return > 0 (price goes UP)
               - target = 0 if next-period return ≤ 0 (price goes DOWN)
            3. Drop NaN rows (from indicator warm-up and forward-looking target)

        Args:
            raw_df:                  Raw OHLCV DataFrame
            forward_returns_period:  How many periods ahead to predict (default: 1)

        Returns:
            DataFrame with features and target column, NaNs dropped

        This creates the 'forward return' — the thing we're trying to predict:

            Math:  r_t = ln(P_(t+1) / P_t)

        CRITICAL: The target is the FUTURE return. We must be careful not to
        include it in our features. The FeaturePipeline only uses PAST data.
        """
        print("=" * 60)
        print("STEP 1: Preparing Data")
        print("=" * 60)

        # 1. Generate engineered features using our Phase 2 pipeline
        print("  → Running FeaturePipeline...")
        data = self.feature_pipeline.generate_features(raw_df)
        print(f"  → Features generated. Shape: {data.shape}")

        # 2. Create forward return (the target we want to predict)
        # We use LOG returns because they're additive and more stationary
        data['forward_return'] = np.log(
            data['close'].shift(-forward_returns_period) / data['close']
        )

        # 3. Binary classification target: UP (1) or DOWN (0)
        data[self.TARGET_COLUMN] = (data['forward_return'] > 0).astype(int)

        # 4. Drop rows with NaN (warm-up period + last row with no future return)
        data = data.dropna(subset=self.FEATURE_COLUMNS + [self.TARGET_COLUMN])

        print(f"  → Target distribution:")
        print(f"     UP   (1): {(data[self.TARGET_COLUMN] == 1).sum()} "
              f"({(data[self.TARGET_COLUMN] == 1).mean():.1%})")
        print(f"     DOWN (0): {(data[self.TARGET_COLUMN] == 0).sum()} "
              f"({(data[self.TARGET_COLUMN] == 0).mean():.1%})")
        print(f"  → Final dataset shape: {data.shape}")

        return data

    # =========================================================================
    # STEP 2: WALK-FORWARD TRAIN/TEST SPLIT
    # =========================================================================
    def walk_forward_split(
        self, data: pd.DataFrame, train_ratio: float = 0.8
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Time-aware train/test split. NO SHUFFLING.

        Why Walk-Forward?
            Standard random train/test split LEAKS future information.
            In walk-forward, we train on [t=0 ... t=n] and test on [t=n+1 ... t=end].
            This mimics how the model would be used in real trading.

            WRONG:  [Train] [Test] [Train] [Test] [Train]  ← future leaks into past
            RIGHT:  [████ Train ████][████ Test ████]      ← train on past, test on future

        Args:
            data:         Prepared DataFrame with features and target
            train_ratio:  Fraction of data for training (default: 80%)

        Returns:
            X_train, X_test, y_train, y_test
        """
        print("\n" + "=" * 60)
        print("STEP 2: Walk-Forward Split")
        print("=" * 60)

        split_idx = int(len(data) * train_ratio)

        train_data = data.iloc[:split_idx]
        test_data = data.iloc[split_idx:]

        X_train = train_data[self.FEATURE_COLUMNS]
        X_test = test_data[self.FEATURE_COLUMNS]
        y_train = train_data[self.TARGET_COLUMN]
        y_test = test_data[self.TARGET_COLUMN]

        print(f"  → Total samples:    {len(data)}")
        print(f"  → Training samples: {len(X_train)} ({train_ratio:.0%})")
        print(f"  → Testing samples:  {len(X_test)} ({1 - train_ratio:.0%})")

        if 'timestamp' in data.columns:
            print(f"  → Train period: {train_data['timestamp'].iloc[0]} → "
                  f"{train_data['timestamp'].iloc[-1]}")
            print(f"  → Test period:  {test_data['timestamp'].iloc[0]} → "
                  f"{test_data['timestamp'].iloc[-1]}")

        return X_train, X_test, y_train, y_test

    # =========================================================================
    # STEP 3: MODEL TRAINING
    # =========================================================================
    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> 'ReturnPredictor':
        """
        Train the XGBoost classifier on the training data.

        XGBoost Training Process (simplified):
            1. Start with an initial prediction (base)
            2. Calculate residual errors
            3. Build a decision tree to predict those errors
            4. Add that tree's predictions (scaled by learning_rate)
            5. Repeat for n_estimators iterations

        Each tree says: "Given these features, the previous trees were
        wrong by THIS MUCH in THIS DIRECTION."

        Returns self for method chaining.
        """
        print("\n" + "=" * 60)
        print("STEP 3: Training XGBoost Model")
        print("=" * 60)

        # Fit the scaler on training data ONLY (prevent data leakage)
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=self.FEATURE_COLUMNS,
            index=X_train.index,
        )

        print(f"  → Fitting XGBoost with {self.model.n_estimators} trees...")
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True

        # Extract feature importance
        importance = self.model.feature_importances_
        self.feature_importance = pd.DataFrame({
            'feature': self.FEATURE_COLUMNS,
            'importance': importance,
        }).sort_values('importance', ascending=False)

        print("  → Training complete!")
        print("\n  Feature Importance Ranking:")
        print("  " + "─" * 40)
        for _, row in self.feature_importance.iterrows():
            bar = "█" * int(row['importance'] * 50)
            print(f"    {row['feature']:<25} {row['importance']:.4f} {bar}")

        return self

    # =========================================================================
    # STEP 4: EVALUATION
    # =========================================================================
    def evaluate(
        self,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        test_returns: Optional[pd.Series] = None,
    ) -> Dict[str, Any]:
        """
        Comprehensive model evaluation with both ML and financial metrics.

        ML Metrics:
            - Accuracy:  What % of predictions were correct?
            - Precision: When we predicted UP, how often were we right?
            - Recall:    Of all actual UPs, how many did we catch?
            - F1 Score:  Harmonic mean of precision and recall

        Financial Metrics:
            - Strategy Return:  Return if we follow the model's signals
            - Sharpe Ratio:     Risk-adjusted return (annualized)
                Math: Sharpe = (E[R] - R_f) / σ(R) * √252
                Where R_f ≈ 0 for simplicity
            - Hit Rate:         Same as accuracy, but in trader's language

        A model with 53% accuracy but Sharpe > 1.5 is EXCELLENT.
        A model with 80% accuracy but Sharpe < 0 is USELESS (overfitting).
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        print("\n" + "=" * 60)
        print("STEP 4: Model Evaluation")
        print("=" * 60)

        # Transform test data using the SAME scaler fitted on training data
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=self.FEATURE_COLUMNS,
            index=X_test.index,
        )

        # Generate predictions
        y_pred = self.model.predict(X_test_scaled)
        y_prob = self.model.predict_proba(X_test_scaled)[:, 1]

        # --- ML Metrics ---
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        print("\n  ┌─── ML METRICS ────────────────────────┐")
        print(f"  │  Accuracy:   {accuracy:.4f}  ({accuracy:.1%})          │")
        print(f"  │  Precision:  {precision:.4f}  ({precision:.1%})          │")
        print(f"  │  Recall:     {recall:.4f}  ({recall:.1%})          │")
        print(f"  │  F1 Score:   {f1:.4f}  ({f1:.1%})          │")
        print("  └────────────────────────────────────────┘")

        print("\n  Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['DOWN', 'UP']))

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        print("  Confusion Matrix:")
        print(f"                Predicted DOWN  Predicted UP")
        print(f"  Actual DOWN       {cm[0][0]:>5}          {cm[0][1]:>5}")
        print(f"  Actual UP         {cm[1][0]:>5}          {cm[1][1]:>5}")

        # --- Financial Metrics ---
        metrics: Dict[str, Any] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'predictions': y_pred,
            'probabilities': y_prob,
        }

        if test_returns is not None:
            # Clean NaN returns (last row has no forward return)
            valid_mask = ~test_returns.isna()
            if valid_mask.sum() > 0:
                metrics.update(self._compute_financial_metrics(
                    y_pred[valid_mask.values], test_returns[valid_mask]
                ))

        self.training_metrics = metrics
        return metrics

    def _compute_financial_metrics(
        self, predictions: np.ndarray, actual_returns: pd.Series
    ) -> Dict[str, float]:
        """
        Compute financial performance metrics for the strategy.

        Strategy Logic:
            - If model predicts UP  (1) → Go LONG  (earn +return if correct)
            - If model predicts DOWN (0) → Go SHORT (earn -return if correct)

        This converts the model's predictions into a P&L stream and computes
        risk-adjusted metrics that a portfolio manager would evaluate.

        Signal mapping: prediction=1 → position=+1, prediction=0 → position=-1
        Strategy return = position * actual_return
        """
        # Convert predictions to positions: 1 → long (+1), 0 → short (-1)
        positions = np.where(predictions == 1, 1, -1)

        # Strategy returns = position × actual market return
        strategy_returns = positions * actual_returns.values

        # --- Sharpe Ratio (Annualized) ---
        # Math: Sharpe = mean(daily_returns) / std(daily_returns) * √252
        # 252 = trading days in a year
        mean_return = np.mean(strategy_returns)
        std_return = np.std(strategy_returns)

        if std_return == 0:
            sharpe_ratio = 0.0
        else:
            sharpe_ratio = (mean_return / std_return) * np.sqrt(252)

        # --- Cumulative Return ---
        cumulative_return = np.sum(strategy_returns)

        # --- Maximum Drawdown ---
        cum_strategy = np.cumsum(strategy_returns)
        running_max = np.maximum.accumulate(cum_strategy)
        drawdowns = cum_strategy - running_max
        max_drawdown = np.min(drawdowns) if len(drawdowns) > 0 else 0

        # --- Win Rate ---
        winning_trades = np.sum(strategy_returns > 0)
        total_trades = len(strategy_returns)
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        # --- Profit Factor ---
        gross_profits = np.sum(strategy_returns[strategy_returns > 0])
        gross_losses = abs(np.sum(strategy_returns[strategy_returns < 0]))
        profit_factor = gross_profits / gross_losses if gross_losses > 0 else float('inf')

        print("\n  ┌─── FINANCIAL METRICS ─────────────────┐")
        print(f"  │  Sharpe Ratio:      {sharpe_ratio:>8.3f}           │")
        print(f"  │  Cumulative Return: {cumulative_return:>8.4f}           │")
        print(f"  │  Max Drawdown:      {max_drawdown:>8.4f}           │")
        print(f"  │  Win Rate:          {win_rate:>8.1%}           │")
        print(f"  │  Profit Factor:     {profit_factor:>8.3f}           │")
        print("  └────────────────────────────────────────┘")

        # --- Interpretation ---
        print("\n  📊 Interpretation:")
        if sharpe_ratio > 2.0:
            print("  🟢 Excellent risk-adjusted returns (Sharpe > 2.0)")
        elif sharpe_ratio > 1.0:
            print("  🟡 Good risk-adjusted returns (Sharpe > 1.0)")
        elif sharpe_ratio > 0:
            print("  🟠 Positive but weak risk-adjusted returns")
        else:
            print("  🔴 Negative Sharpe — strategy LOSES money on risk-adjusted basis")

        if win_rate > 0.55:
            print("  🟢 Strong directional accuracy (> 55%)")
        elif win_rate > 0.50:
            print("  🟡 Marginal edge (50-55%) — viable with good risk management")
        else:
            print("  🔴 Below random — model may be inversely predictive")

        return {
            'sharpe_ratio': sharpe_ratio,
            'cumulative_return': cumulative_return,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'profit_factor': profit_factor,
        }

    # =========================================================================
    # STEP 5: PREDICTION
    # =========================================================================
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions on new data.

        Args:
            X: DataFrame with feature columns

        Returns:
            Array of predictions (1=UP, 0=DOWN)
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        X_scaled = pd.DataFrame(
            self.scaler.transform(X[self.FEATURE_COLUMNS]),
            columns=self.FEATURE_COLUMNS,
            index=X.index,
        )
        return self.model.predict(X_scaled)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate probability predictions.

        Returns:
            Array of shape (n_samples, 2) with probabilities for [DOWN, UP]
            
        Usage:
            proba = predictor.predict_proba(X)
            confidence = proba[:, 1]  # probability of going UP
            
        In Trading:
            - P(UP) > 0.6 → Strong BUY signal
            - P(UP) > 0.5 → Weak BUY signal
            - P(UP) < 0.4 → Strong SELL signal
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        X_scaled = pd.DataFrame(
            self.scaler.transform(X[self.FEATURE_COLUMNS]),
            columns=self.FEATURE_COLUMNS,
            index=X.index,
        )
        return self.model.predict_proba(X_scaled)

    # =========================================================================
    # STEP 6: MODEL PERSISTENCE
    # =========================================================================
    def save_model(self, filepath: str = "data/trained_model.joblib") -> str:
        """
        Save the trained model and scaler to disk.

        Why Joblib over Pickle?
            Joblib is optimized for objects with large numpy arrays (like our
            model's internal tree structures). It's faster and more efficient.
        """
        if not self.is_trained:
            raise ValueError("Model not trained. Call train() first.")

        # Ensure directory exists
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)

        # Save as a bundle: model + scaler + feature columns
        bundle = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.FEATURE_COLUMNS,
            'metrics': self.training_metrics,
            'feature_importance': self.feature_importance,
        }
        joblib.dump(bundle, filepath)
        print(f"\n  💾 Model saved to: {filepath}")
        return filepath

    def load_model(self, filepath: str = "data/trained_model.joblib") -> 'ReturnPredictor':
        """
        Load a previously trained model from disk.
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No model found at {filepath}")

        bundle = joblib.load(filepath)
        self.model = bundle['model']
        self.scaler = bundle['scaler']
        self.training_metrics = bundle.get('metrics', {})
        self.feature_importance = bundle.get('feature_importance', None)
        self.is_trained = True

        print(f"\n  📂 Model loaded from: {filepath}")
        return self

    # =========================================================================
    # FULL PIPELINE (Convenience Method)
    # =========================================================================
    def run_full_pipeline(
        self,
        raw_df: pd.DataFrame,
        train_ratio: float = 0.8,
        save_path: Optional[str] = "data/trained_model.joblib",
    ) -> Dict[str, Any]:
        """
        Execute the complete ML pipeline end-to-end.

        This is the "one-click" method that runs:
            1. Feature engineering
            2. Target creation
            3. Walk-forward split
            4. Model training
            5. Evaluation
            6. Model saving

        Args:
            raw_df:       Raw OHLCV DataFrame
            train_ratio:  Train/test split ratio
            save_path:    Where to save the model (None to skip saving)

        Returns:
            Dictionary with all evaluation metrics
        """
        print("╔" + "═" * 58 + "╗")
        print("║       ADVANCED ML PREDICTION PIPELINE                    ║")
        print("║       XGBoost Return Direction Classifier                ║")
        print("╚" + "═" * 58 + "╝")

        # Step 1: Prepare data
        data = self.prepare_data(raw_df)

        # Step 2: Walk-forward split
        X_train, X_test, y_train, y_test = self.walk_forward_split(data, train_ratio)

        # Step 3: Train model
        self.train(X_train, y_train)

        # Step 4: Evaluate with financial metrics
        # Extract actual forward returns for Sharpe calculation
        split_idx = int(len(data) * train_ratio)
        test_returns = data.iloc[split_idx:]['forward_return']

        metrics = self.evaluate(X_test, y_test, test_returns=test_returns)

        # Step 5: Save model
        if save_path:
            self.save_model(save_path)

        print("\n" + "═" * 60)
        print("  Pipeline complete! Model trained and evaluated.")
        print("═" * 60)

        return metrics


# =============================================================================
# STANDALONE EXECUTION
# =============================================================================
if __name__ == "__main__":
    from src.market_data.data_loader import DataLoader

    print("Loading TSLA data...")
    loader = DataLoader()
    symbol = "TSLA"
    df = loader.get_local_data(symbol)

    if df.empty:
        print(f"No local data for {symbol}. Fetching from yfinance...")
        df = loader.load_historical_data(symbol, start_date="2023-01-01")

    if not df.empty:
        predictor = ReturnPredictor()
        metrics = predictor.run_full_pipeline(df)
    else:
        print("ERROR: Could not load data.")
