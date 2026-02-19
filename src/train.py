"""Training script with LightGBM and Optuna optimization"""
import pandas as pd
import numpy as np
import lightgbm as lgb
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
import joblib
import warnings
import os
from pathlib import Path

warnings.filterwarnings('ignore')

# Import the updated preprocessing functions
from preprocessing import preprocess_with_target_encoding, FeatureSegregator
from config import config


class HousePriceTrainer:
    """Handles model training with Optuna optimization"""

    def __init__(self):
        self.segregator = None
        self.preprocessor = None
        self.model = None
        self.best_params = None
        self.feature_names = None
        self.X_train_processed = None
        self.X_test_processed = None
        self.complete_pipeline = None

    def prepare_data(self, df, target_col='SalePrice'):
        """Prepare data for training"""
        # Drop Id column if exists
        if 'Id' in df.columns:
            df = df.drop(columns=['Id'])

        # Separate features and target
        if target_col in df.columns:
            X = df.drop(columns=[target_col])
            y = df[target_col]
        else:
            raise ValueError(f"Target column '{target_col}' not found in dataframe")

        # Log transform target (house prices are typically skewed)
        y_log = np.log1p(y)

        print(f"✅ Data prepared: {X.shape[0]} samples, {X.shape[1]} features")
        print(f"   Target range: ${y.min():,.0f} - ${y.max():,.0f}")
        print(f"   Log target range: {y_log.min():.2f} - {y_log.max():.2f}")

        return X, y, y_log

    def preprocess_data(self, X_train, X_test, y_train):
        """
        Preprocess data with proper target encoding handling
        This uses the updated preprocessing function
        """
        print("\n🔧 Preprocessing data with target encoding...")

        # This function returns processed data AND the fitted transformers
        X_train_proc, X_test_proc, self.segregator = preprocess_with_target_encoding(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            missing_threshold=config.MISSING_THRESHOLD
        )

        self.X_train_processed = X_train_proc
        self.X_test_processed = X_test_proc

        # Store feature names
        if hasattr(X_train_proc, 'columns'):
            self.feature_names = X_train_proc.columns.tolist()
        else:
            self.feature_names = [f"feature_{i}" for i in range(X_train_proc.shape[1])]

        print(f"\n✅ Preprocessing complete:")
        print(f"   Training features: {self.X_train_processed.shape}")
        print(f"   Test features: {self.X_test_processed.shape}")
        print(f"   Total features created: {len(self.feature_names)}")

        return self.X_train_processed, self.X_test_processed

    def objective(self, trial, X_train, y_train, X_val, y_val):
        """Optuna objective function for hyperparameter optimization"""

        # Define hyperparameter search space
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'verbosity': -1,
            'random_state': config.RANDOM_STATE,

            # Hyperparameters to tune
            'num_leaves': trial.suggest_int('num_leaves', 20, 300),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
            'min_split_gain': trial.suggest_float('min_split_gain', 0.0, 1.0),
        }

        # Create and train model
        model = lgb.LGBMRegressor(**params)

        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric='rmse',
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)]
        )

        # Predict and calculate RMSE
        y_pred = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))

        return rmse

    def optimize_hyperparameters(self, X_train, y_train, n_trials=config.OPTUNA_N_TRIALS):
        """Run Optuna hyperparameter optimization"""

        # Split training data for validation during optimization
        X_train_opt, X_val_opt, y_train_opt, y_val_opt = train_test_split(
            X_train, y_train,
            test_size=config.VALIDATION_SIZE,
            random_state=config.RANDOM_STATE
        )

        print(f"\n🔍 Optimization split:")
        print(f"   Training: {X_train_opt.shape[0]} samples")
        print(f"   Validation: {X_val_opt.shape[0]} samples")

        # Create study
        study = optuna.create_study(
            direction='minimize',
            sampler=TPESampler(seed=config.RANDOM_STATE),
            pruner=optuna.pruners.MedianPruner()
        )

        # Optimize
        print(f"\n🔍 Starting Optuna hyperparameter optimization ({n_trials} trials)...")

        study.optimize(
            lambda trial: self.objective(trial, X_train_opt, y_train_opt, X_val_opt, y_val_opt),
            n_trials=n_trials,
            timeout=config.OPTUNA_TIMEOUT,
            show_progress_bar=True
        )

        # Print best results
        print(f"\n✅ Best trial:")
        print(f"   RMSE: {study.best_value:.4f}")
        print(f"   Best hyperparameters:")
        for key, value in study.best_params.items():
            print(f"     {key}: {value}")

        self.best_params = study.best_params
        return study.best_params

    def train(self, X_train, y_train):
        """Train final model with best parameters"""

        if self.best_params is None:
            print("⚠️ No best parameters found. Using default parameters.")
            self.best_params = {
                'num_leaves': 31,
                'max_depth': -1,
                'learning_rate': 0.1,
                'n_estimators': 500,
            }

        # Add fixed parameters
        self.best_params.update({
            'objective': 'regression',
            'metric': 'rmse',
            'boosting_type': 'gbdt',
            'random_state': config.RANDOM_STATE,
            'verbosity': -1,
            'n_jobs': -1
        })

        print(f"\n🚀 Training final model with {len(self.best_params)-6} optimized parameters...")

        # Create and train model
        self.model = lgb.LGBMRegressor(**self.best_params)

        # Train with early stopping
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train)],
            eval_metric='rmse',
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(50)]
        )

        print(f"✅ Model training complete!")
        print(f"   Best iteration: {self.model.best_iteration_}")
        print(f"   Best score: {self.model.best_score_['training']['rmse']:.4f}")

        return self.model

    def build_complete_pipeline(self, X_train_raw):
        """
        Build a pipeline that matches the preprocessing done in preprocess_data
        """
        if self.model is None:
            raise ValueError("Model not trained yet. Run train first.")

        # Get the feature dictionary from segregator
        feature_dict = self.segregator.get_feature_dict()

        # Create preprocessor using the SAME function
        from preprocessing import create_preprocessing_pipeline
        self.preprocessor = create_preprocessing_pipeline(feature_dict)

        # Fit the preprocessor on RAW training data
        # This ensures it learns the same transformations
        print("\n🔧 Fitting preprocessor on raw training data...")
        self.preprocessor.fit(X_train_raw)

        # Verify the preprocessor output matches our processed data
        X_test_transform = self.preprocessor.transform(X_train_raw.head(1))
        print(f"   Preprocessor test output shape: {X_test_transform.shape}")
        print(f"   Expected shape: {self.X_train_processed.shape[1]}")

        # Create complete pipeline
        self.complete_pipeline = Pipeline([
            ('preprocessor', self.preprocessor),
            ('model', self.model)
        ])

        print("\n✅ Built complete pipeline with steps:")
        print(f"   Step 1: preprocessor (handles ALL preprocessing)")
        print(f"   Step 2: model (makes predictions)")

        return self.complete_pipeline

    def evaluate(self, X_test, y_test, y_original=None):
        """Evaluate model performance with multiple metrics"""

        if self.model is None:
            raise ValueError("Model not trained yet. Call train() first.")

        # Predict
        y_pred = self.model.predict(X_test)

        # Calculate metrics
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # Calculate adjusted R²
        n = len(y_test)
        k = X_test.shape[1]
        adj_r2 = 1 - ((1 - r2) * (n - 1) / (n - k - 1))

        print("\n" + "="*60)
        print("📊 MODEL EVALUATION (Log Scale)")
        print("="*60)
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  R² Score: {r2:.4f}")
        print(f"  Adjusted R²: {adj_r2:.4f}")
        print(f"  Features used: {k}")

        # If original scale targets provided, evaluate on original scale
        if y_original is not None:
            # Convert predictions back from log scale
            y_pred_original = np.expm1(y_pred)
            y_test_original = np.expm1(y_test)

            rmse_orig = np.sqrt(mean_squared_error(y_test_original, y_pred_original))
            mae_orig = mean_absolute_error(y_test_original, y_pred_original)
            r2_orig = r2_score(y_test_original, y_pred_original)

            # Calculate percentage errors
            mape = np.mean(np.abs((y_test_original - y_pred_original) / y_test_original)) * 100

            print("\n" + "="*60)
            print("📊 MODEL EVALUATION (Original Scale)")
            print("="*60)
            print(f"  RMSE: ${rmse_orig:,.2f}")
            print(f"  MAE: ${mae_orig:,.2f}")
            print(f"  R² Score: {r2_orig:.4f}")
            print(f"  MAPE: {mape:.2f}%")

            # Sample predictions
            print("\n📝 Sample Predictions (first 5):")
            print(f"  {'Actual':>12} {'Predicted':>12} {'Error':>10} {'Error %':>8}")
            print(f"  {'-'*45}")
            for i in range(min(5, len(y_test_original))):
                actual = y_test_original.iloc[i] if hasattr(y_test_original, 'iloc') else y_test_original[i]
                pred = y_pred_original[i]
                error = pred - actual
                error_pct = (error / actual) * 100
                print(f"  ${actual:>10,.0f} ${pred:>10,.0f} ${error:>+9,.0f} {error_pct:>+7.1f}%")

        return {
            'rmse_log': rmse,
            'mae_log': mae,
            'r2': r2,
            'adj_r2': adj_r2,
            'rmse': rmse_orig if y_original is not None else None,
            'mae': mae_orig if y_original is not None else None,
            'mape': mape if y_original is not None else None
        }

    def save_model(self, filepath=config.MODEL_PATH):
        """Save the trained model and preprocessing objects"""

        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Save model
        model_path = filepath
        joblib.dump(self.model, model_path)
        print(f"\n💾 Model saved to: {model_path}")

        # Save segregator
        segregator_path = filepath.replace('.pkl', '_segregator.pkl')
        joblib.dump(self.segregator, segregator_path)
        print(f"💾 Feature segregator saved to: {segregator_path}")

        # Save feature names
        feature_names_path = filepath.replace('.pkl', '_features.pkl')
        joblib.dump(self.feature_names, feature_names_path)
        print(f"💾 Feature names saved to: {feature_names_path}")

        # Save best parameters
        params_path = filepath.replace('.pkl', '_params.pkl')
        joblib.dump(self.best_params, params_path)
        print(f"💾 Best parameters saved to: {params_path}")

        # Save training info
        info = {
            'n_features': len(self.feature_names) if self.feature_names else None,
            'best_rmse': self.model.best_score_['training']['rmse'] if hasattr(self.model, 'best_score_') else None,
            'best_iteration': self.model.best_iteration_ if hasattr(self.model, 'best_iteration_') else None,
            'model_type': type(self.model).__name__
        }
        info_path = filepath.replace('.pkl', '_info.pkl')
        joblib.dump(info, info_path)
        print(f"💾 Training info saved to: {info_path}")

        # Save the complete pipeline
        if self.complete_pipeline is not None:
            pipeline_path = filepath.replace('.pkl', '_complete_pipeline.pkl')
            joblib.dump(self.complete_pipeline, pipeline_path)
            print(f"💾 Complete pipeline saved to: {pipeline_path}")
            print(f"   This ONE file contains ALL preprocessing rules + model!")
        else:
            print("⚠️ Complete pipeline not built. Call build_complete_pipeline() first.")

        return {
            'model': model_path,
            'segregator': segregator_path,
            'features': feature_names_path,
            'params': params_path,
            'info': info_path,
            'pipeline': pipeline_path if self.complete_pipeline else None
        }

    def get_feature_importance(self, top_n=20):
        """
        Get feature importance as a DataFrame sorted in descending order
        No plotting - just clean DataFrame output
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        if not hasattr(self.model, 'feature_importances_'):
            print("⚠️ Model doesn't have feature_importances_ attribute")
            return None

        # Get feature importances
        feature_importances = self.model.feature_importances_

        # Ensure feature_names matches the length of feature_importances_
        if self.feature_names is None:
            self.feature_names = [f"Feature_{i}" for i in range(len(feature_importances))]
            print(f"⚠️ No feature names found. Created generic names.")
        elif len(self.feature_names) != len(feature_importances):
            print(f"⚠️ Feature names length ({len(self.feature_names)}) doesn't match importances length ({len(feature_importances)})")
            if len(self.feature_names) > len(feature_importances):
                self.feature_names = self.feature_names[:len(feature_importances)]
            else:
                self.feature_names.extend([f"Feature_{i}" for i in range(len(self.feature_names), len(feature_importances))])

        # Create importance dataframe
        importance_df = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': feature_importances
        })

        # Sort by importance in descending order
        importance_df = importance_df.sort_values('Importance', ascending=False).reset_index(drop=True)

        # Add percentage column
        total_importance = importance_df['Importance'].sum()
        importance_df['Importance_%'] = (importance_df['Importance'] / total_importance * 100).round(2)

        # Add cumulative percentage
        importance_df['Cumulative_%'] = importance_df['Importance_%'].cumsum().round(2)

        # Add rank column
        importance_df.insert(0, 'Rank', range(1, len(importance_df) + 1))

        print("\n" + "="*100)
        print(f"📊 FEATURE IMPORTANCE (Top {min(top_n, len(importance_df))} of {len(importance_df)} features)")
        print("="*100)

        display_df = importance_df.head(top_n).copy()
        display_df['Importance'] = display_df['Importance'].apply(lambda x: f"{x:.0f}")
        display_df['Importance_%'] = display_df['Importance_%'].apply(lambda x: f"{x:.2f}%")
        display_df['Cumulative_%'] = display_df['Cumulative_%'].apply(lambda x: f"{x:.2f}%")
        print(display_df.to_string(index=False))

        return importance_df


def main():
    """Main training function"""

    print("="*70)
    print("🏠 HOUSE PRICE PREDICTION - TRAINING PIPELINE")
    print("="*70)

    # Check if data file exists
    if not os.path.exists(config.DATA_PATH):
        print(f"❌ Data file not found at: {config.DATA_PATH}")
        print("Please check the DATA_PATH in config.py")
        return None

    # Load data
    print(f"\n📂 Loading data from: {config.DATA_PATH}")
    df = pd.read_csv(config.DATA_PATH)
    print(f"✅ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    # Initialize trainer
    trainer = HousePriceTrainer()

    # Prepare data
    X, y, y_log = trainer.prepare_data(df)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE
    )

    # Keep original scale targets for evaluation
    _, y_train_orig, _ = trainer.prepare_data(df)
    _, y_test_orig = train_test_split(y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE)

    print(f"\n📊 Data Split:")
    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Test set: {X_test.shape[0]} samples")

    # Preprocess data
    X_train_proc, X_test_proc = trainer.preprocess_data(X_train, X_test, y_train)

    # Optimize hyperparameters
    trainer.optimize_hyperparameters(X_train_proc, y_train, n_trials=config.OPTUNA_N_TRIALS)

    # Train final model
    trainer.train(X_train_proc, y_train)

    # Build complete pipeline using RAW training data
    trainer.build_complete_pipeline(X_train)

    # Evaluate model
    trainer.evaluate(X_test_proc, y_test, y_test_orig)

    # Show feature importance
    trainer.get_feature_importance(top_n=15)

    # Save model
    saved_paths = trainer.save_model()

    print("\n" + "="*70)
    print("✅ TRAINING COMPLETE!")
    print("="*70)
    print(f"Model saved to: {saved_paths['model']}")
    print(f"Complete pipeline saved to: {saved_paths['pipeline']}")

    return trainer


if __name__ == "__main__":
    trainer = main()