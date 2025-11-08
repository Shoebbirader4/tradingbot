"""
XGBoost baseline model for trading predictions.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score, make_scorer
import joblib
import logging
from typing import Tuple, Dict, Optional, Any
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)


def safe_roc_auc_score(y_true, y_score):
    """Calculate ROC AUC score with protection against single-class test sets.
    
    Args:
        y_true: True binary labels
        y_score: Target scores (probabilities)
        
    Returns:
        AUC score or NaN if only one class is present
    """
    try:
        # Check if we have both classes
        unique_classes = np.unique(y_true)
        if len(unique_classes) < 2:
            logger.warning(f"Only one class present in y_true: {unique_classes}. Cannot calculate AUC.")
            return float('nan')
        
        return roc_auc_score(y_true, y_score)
    except ValueError as e:
        logger.warning(f"Error calculating AUC: {e}. Returning NaN.")
        return float('nan')


def safe_auc_scorer(y_true, y_score):
    """Safe AUC scorer for cross-validation that handles single-class folds.
    
    Args:
        y_true: True binary labels
        y_score: Target scores (probabilities)
        
    Returns:
        AUC score or 0.5 (random performance) if only one class is present
    """
    try:
        # Check if we have both classes
        unique_classes = np.unique(y_true)
        if len(unique_classes) < 2:
            logger.debug(f"Single class in CV fold: {unique_classes}. Returning neutral score (0.5)")
            return 0.5  # Neutral score for single-class folds
        
        return roc_auc_score(y_true, y_score)
    except ValueError as e:
        logger.debug(f"AUC calculation error in CV fold: {e}. Returning neutral score (0.5)")
        return 0.5  # Neutral score when AUC cannot be calculated


class XGBoostTrader:
    """XGBoost model for trading predictions."""
    
    def __init__(self, 
                 n_estimators: int = 100,
                 max_depth: int = 6,
                 learning_rate: float = 0.1,
                 subsample: float = 0.8,
                 colsample_bytree: float = 0.8,
                 random_state: int = 42):
        """Initialize XGBoost model.
        
        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Learning rate
            subsample: Subsample ratio
            colsample_bytree: Feature subsample ratio
            random_state: Random seed
        """
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            eval_metric='logloss',
            use_label_encoder=False
        )
        
        self.feature_importance = None
        self.is_fitted = False
        self.feature_names = None
    
    def train(self, 
              X_train: pd.DataFrame, 
              y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None,
              y_val: Optional[pd.Series] = None,
              early_stopping_rounds: int = 10) -> Dict[str, Any]:
        """Train the XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            early_stopping_rounds: Early stopping rounds
            
        Returns:
            Training metrics dictionary
        """
        logger.info(f"Training XGBoost with {len(X_train)} samples, {X_train.shape[1]} features")
        
        self.feature_names = list(X_train.columns)
        
        # Prepare evaluation set
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        # Train model
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            early_stopping_rounds=early_stopping_rounds,
            verbose=False
        )
        
        self.is_fitted = True
        
        # Store feature importance
        self.feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Calculate training metrics
        train_pred = self.model.predict(X_train)
        train_proba = self.model.predict_proba(X_train)[:, 1]
        
        metrics = {
            'train_accuracy': accuracy_score(y_train, train_pred),
            'train_auc': safe_roc_auc_score(y_train, train_proba),
            'best_iteration': self.model.best_iteration if hasattr(self.model, 'best_iteration') else None
        }
        
        if X_val is not None and y_val is not None:
            val_pred = self.model.predict(X_val)
            val_proba = self.model.predict_proba(X_val)[:, 1]
            metrics.update({
                'val_accuracy': accuracy_score(y_val, val_pred),
                'val_auc': safe_roc_auc_score(y_val, val_proba)
            })
        
        logger.info(f"Training complete. Train AUC: {metrics['train_accuracy']:.4f}")
        return metrics
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions.
        
        Args:
            X: Features DataFrame
            
        Returns:
            Predicted classes
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities.
        
        Args:
            X: Features DataFrame
            
        Returns:
            Predicted probabilities
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before making predictions")
        
        return self.model.predict_proba(X)[:, 1]  # Return probability of positive class
    
    def hyperparameter_search(self, 
                            X_train: pd.DataFrame, 
                            y_train: pd.Series,
                            cv_folds: int = 3) -> Dict[str, Any]:
        """Perform hyperparameter search.
        
        Args:
            X_train: Training features
            y_train: Training targets
            cv_folds: Number of CV folds
            
        Returns:
            Best parameters and score
        """
        logger.info("Starting hyperparameter search")
        
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        }
        
        # Use TimeSeriesSplit for time series data
        tscv = TimeSeriesSplit(n_splits=cv_folds)
        
        # Create safe AUC scorer for cross-validation
        safe_scorer = make_scorer(safe_auc_scorer, needs_proba=True)
        
        grid_search = GridSearchCV(
            self.model,
            param_grid,
            cv=tscv,
            scoring=safe_scorer,
            n_jobs=-1,
            verbose=1
        )
        
        try:
            grid_search.fit(X_train, y_train)
            
            # Update model with best parameters
            self.model = grid_search.best_estimator_
            self.is_fitted = True
            
            # Safe reporting of results
            best_score = grid_search.best_score_
            if np.isnan(best_score):
                logger.warning("Best CV score is NaN - may indicate single-class folds")
                best_score_str = "NaN (single-class folds detected)"
            else:
                best_score_str = f"{best_score:.4f}"
            
            logger.info(f"Best parameters: {grid_search.best_params_}")
            logger.info(f"Best CV score: {best_score_str}")
            
            return {
                'best_params': grid_search.best_params_,
                'best_score': grid_search.best_score_,
                'cv_results': grid_search.cv_results_
            }
            
        except Exception as e:
            logger.error(f"Hyperparameter search failed: {e}")
            # Return default parameters if search fails
            return {
                'best_params': {},
                'best_score': 0.5,  # Neutral score
                'cv_results': {},
                'error': str(e)
            }
    
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
        """Evaluate model performance.
        
        Args:
            X_test: Test features
            y_test: Test targets
            
        Returns:
            Evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before evaluation")
        
        # Make predictions
        y_pred = self.predict(X_test)
        y_proba = self.predict_proba(X_test)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'auc': safe_roc_auc_score(y_test, y_proba),
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        logger.info(f"Test accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"Test AUC: {metrics['auc']:.4f}")
        
        return metrics
    
    def plot_feature_importance(self, top_n: int = 20, figsize: Tuple[int, int] = (10, 8)):
        """Plot feature importance.
        
        Args:
            top_n: Number of top features to plot
            figsize: Figure size
        """
        if self.feature_importance is None:
            raise ValueError("Model must be trained to plot feature importance")
        
        plt.figure(figsize=figsize)
        top_features = self.feature_importance.head(top_n)
        
        sns.barplot(data=top_features, x='importance', y='feature')
        plt.title(f'Top {top_n} Feature Importance')
        plt.xlabel('Importance')
        plt.tight_layout()
        plt.show()
    
    def save_model(self, filepath: str):
        """Save model to file.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            'model': self.model,
            'feature_importance': self.feature_importance,
            'feature_names': self.feature_names,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model from file.
        
        Args:
            filepath: Path to load the model from
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.feature_importance = model_data['feature_importance']
        self.feature_names = model_data['feature_names']
        self.is_fitted = model_data['is_fitted']
        
        logger.info(f"Model loaded from {filepath}")
    
    def get_feature_importance(self, top_n: Optional[int] = None) -> pd.DataFrame:
        """Get feature importance DataFrame.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            Feature importance DataFrame
        """
        if self.feature_importance is None:
            raise ValueError("Model must be trained to get feature importance")
        
        if top_n is not None:
            return self.feature_importance.head(top_n)
        
        return self.feature_importance


# Example usage (SAFE - uses synthetic data for demonstration)
if __name__ == "__main__":
    import os
    
    # Skip examples in CI environments to avoid output
    if os.getenv('CI') or os.getenv('GITHUB_ACTIONS') or os.getenv('PYTEST_CURRENT_TEST'):
        print("Skipping XGBoost model example in CI environment")
        exit(0)
    
    print("XGBoost Trading Model Example")
    print("="*40)
    print("Using synthetic data for safe demonstration")
    
    try:
        # Load sample data (synthetic - safe for testing)
        from sklearn.datasets import make_classification
        import os
        
        print("Generating synthetic classification data...")
        # Generate sample data that mimics trading features
        X, y = make_classification(
            n_samples=10000, 
            n_features=50, 
            n_informative=30, 
            n_redundant=10, 
            n_clusters_per_class=1, 
            random_state=42
        )
        
        X_df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
        y_series = pd.Series(y)
        
        print(f"✓ Generated {len(X_df)} samples with {X_df.shape[1]} features")
        
        # Split data chronologically (as would be done with real trading data)
        split_idx = int(0.8 * len(X_df))
        X_train, X_test = X_df[:split_idx], X_df[split_idx:]
        y_train, y_test = y_series[:split_idx], y_series[split_idx:]
        
        print(f"✓ Split: {len(X_train)} train, {len(X_test)} test samples")
        
        # Initialize and train model
        print("\nTraining XGBoost model...")
        model = XGBoostTrader(n_estimators=50, max_depth=4)  # Smaller for demo
        
        # Train model
        metrics = model.train(X_train, y_train, X_test, y_test)
        print(f"✓ Training metrics: {metrics}")
        
        # Evaluate model
        eval_metrics = model.evaluate(X_test, y_test)
        print(f"✓ Test metrics: Accuracy={eval_metrics['accuracy']:.4f}, AUC={eval_metrics['auc']:.4f}")
        
        # Create models directory if it doesn't exist
        os.makedirs('models', exist_ok=True)
        
        # Save model
        model_path = 'models/xgb_example_model.joblib'
        model.save_model(model_path)
        print(f"✓ Model saved to {model_path}")
        
        # Load model (test serialization)
        new_model = XGBoostTrader()
        new_model.load_model(model_path)
        print("✓ Model loaded successfully")
        
        # Make predictions
        predictions = new_model.predict_proba(X_test[:10])
        print(f"✓ Sample predictions: {predictions}")
        
        # Show feature importance
        if hasattr(new_model, 'feature_importance') and new_model.feature_importance is not None:
            top_features = new_model.feature_importance.head(5)
            print(f"\nTop 5 features:")
            for _, row in top_features.iterrows():
                print(f"  {row['feature']}: {row['importance']:.4f}")
        
        print(f"\n✅ XGBoost example completed successfully!")
        print(f"Model ready for backtesting with: python src/cli.py backtest --model {model_path}")
        
    except Exception as e:
        print(f"❌ Error in XGBoost example: {e}")
        import traceback
        traceback.print_exc()
    
    print("="*40)