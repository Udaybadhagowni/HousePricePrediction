"""Test the trained model on test.csv dataset"""
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

from config import config


class ModelTester:
    """Test the trained model on test data"""

    def __init__(self, model_path=config.MODEL_PATH):
        """Load the trained model and associated files"""

        print("="*70)
        print("📊 HOUSE PRICE PREDICTION - MODEL TESTING")
        print("="*70)

        # Load model
        self.model_path = model_path
        self.model = None
        self.feature_names = None
        self.best_params = None
        self.expected_features = None

        self.load_model()

    def load_model(self):
        """Load the trained model and associated objects"""

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at: {self.model_path}")

        print(f"\n📂 Loading model from: {self.model_path}")

        # Load model
        self.model = joblib.load(self.model_path)

        # Load feature names
        features_path = self.model_path.replace('.pkl', '_features.pkl')
        if os.path.exists(features_path):
            self.feature_names = joblib.load(features_path)
            # CRITICAL FIX: Ensure feature names are strings
            if self.feature_names is not None:
                self.feature_names = [str(f) for f in self.feature_names]
            self.expected_features = len(self.feature_names) if self.feature_names else None
            print(f"✅ Loaded feature names ({self.expected_features} features)")
        else:
            print(f"⚠️ No feature names file found at: {features_path}")
            self.feature_names = None
            self.expected_features = None

        # Load best parameters
        params_path = self.model_path.replace('.pkl', '_params.pkl')
        if os.path.exists(params_path):
            self.best_params = joblib.load(params_path)
            print(f"✅ Loaded best parameters")

        print(f"✅ Model loaded successfully!")
        if hasattr(self.model, 'best_iteration_'):
            print(f"   Model type: {type(self.model).__name__}")
            print(f"   Best iteration: {self.model.best_iteration_}")
        if self.expected_features:
            print(f"   Expected features: {self.expected_features}")

    def load_test_data(self, test_path='data/test.csv'):
        """Load test data"""

        if not os.path.exists(test_path):
            # Try alternative paths
            alternative_paths = [
                'test.csv',
                '../data/test.csv',
                '../../data/test.csv',
                './test.csv'
            ]

            for path in alternative_paths:
                if os.path.exists(path):
                    test_path = path
                    break
            else:
                raise FileNotFoundError(f"Test data not found. Tried: {test_path}")

        print(f"\n📂 Loading test data from: {test_path}")
        df = pd.read_csv(test_path)
        print(f"✅ Test data loaded: {df.shape[0]} rows, {df.shape[1]} columns")

        return df

    def prepare_test_data(self, df, target_col='SalePrice'):
        """Prepare test data"""

        has_target = target_col in df.columns

        if has_target:
            X = df.drop(columns=[target_col])
            y = df[target_col]
            print(f"✅ Target column '{target_col}' found")
        else:
            X = df
            y = None
            print(f"⚠️ Target column '{target_col}' not found")

        # Save Id column if exists
        id_values = None
        if 'Id' in X.columns:
            id_values = X['Id'].copy()
            X = X.drop(columns=['Id'])
            print(f"✅ Dropped 'Id' column (saved for reference)")

        return X, y, id_values, has_target

    def align_features_with_training(self, X_test):
        """
        CRITICAL: Align test data features to match training features exactly
        """
        print("\n🔧 Aligning features with training data...")

        if self.feature_names is None:
            print("⚠️ No feature names from training - using test data as is")
            return X_test

        # CRITICAL FIX: Ensure feature_names are strings
        feature_names_str = [str(f) for f in self.feature_names]

        print(f"   Training features: {len(feature_names_str)}")
        print(f"   Test features: {X_test.shape[1]}")

        # Create a new DataFrame with exactly the training feature columns
        aligned_df = pd.DataFrame(index=range(len(X_test)))

        # Track which features we've handled
        features_found = 0
        features_added = 0

        for feat in feature_names_str:
            if feat in X_test.columns:
                # Feature exists in test data - use it
                aligned_df[feat] = X_test[feat].values
                features_found += 1
            elif feat.endswith('_missing'):
                # This is a missing indicator column - set to 0 (not missing)
                aligned_df[feat] = 0
                features_added += 1
            else:
                # For any other missing feature, try to infer appropriate default
                # Check if it might be a numerical feature
                if any(c in feat for c in ['LotArea', 'Year', 'SF', 'Area', 'Qual', 'Cond']):
                    # Numerical feature - use 0
                    aligned_df[feat] = 0
                else:
                    # Categorical encoded feature - use 0
                    aligned_df[feat] = 0
                features_added += 1

        print(f"   ✅ Features found in test data: {features_found}")
        print(f"   ✅ Features added (default values): {features_added}")
        print(f"   ✅ Total features after alignment: {aligned_df.shape[1]}")

        return aligned_df

    def predict(self, X):
        """Make predictions with feature count validation"""

        print("\n🤖 Making predictions...")

        # Double-check feature count before prediction
        if self.expected_features and X.shape[1] != self.expected_features:
            print(f"⚠️ Feature count mismatch! Expected {self.expected_features}, Got {X.shape[1]}")
            print("   Attempting prediction with shape check disabled...")

            try:
                predictions_log = self.model.predict(X, predict_disable_shape_check=True)
                predictions = np.expm1(predictions_log)
                print(f"✅ Predictions generated (with shape check disabled)")
                return predictions, predictions_log
            except Exception as e:
                raise ValueError(f"Prediction failed even with shape check disabled: {str(e)}")

        # Normal prediction
        try:
            predictions_log = self.model.predict(X)
            predictions = np.expm1(predictions_log)
            print(f"✅ Predictions generated for {len(predictions)} samples")
            return predictions, predictions_log
        except Exception as e:
            print(f"❌ Prediction failed: {str(e)}")
            # Try with shape check disabled as fallback
            try:
                print("   Retrying with shape check disabled...")
                predictions_log = self.model.predict(X, predict_disable_shape_check=True)
                predictions = np.expm1(predictions_log)
                print(f"✅ Predictions generated (with shape check disabled)")
                return predictions, predictions_log
            except:
                raise

    def calculate_metrics(self, y_true, y_pred, y_pred_log=None, y_true_log=None, n_features=None):
        """Calculate all metrics"""

        metrics = {}

        # Original scale metrics
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        # Calculate percentage errors (avoid division by zero)
        y_true_safe = np.where(y_true == 0, 1e-10, y_true)
        mape = np.mean(np.abs((y_true - y_pred) / y_true_safe)) * 100
        mdape = np.median(np.abs((y_true - y_pred) / y_true_safe)) * 100
        max_error = np.max(np.abs(y_true - y_pred))

        metrics['original'] = {
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape,
            'MdAPE': mdape,
            'Max Error': max_error
        }

        # Log scale metrics
        if y_pred_log is not None and y_true_log is not None:
            rmse_log = np.sqrt(mean_squared_error(y_true_log, y_pred_log))
            mae_log = mean_absolute_error(y_true_log, y_pred_log)
            r2_log = r2_score(y_true_log, y_pred_log)

            # Calculate adjusted R²
            n = len(y_true_log)
            k = n_features if n_features is not None else 1

            if (n - k - 1) > 0:
                adj_r2_log = 1 - ((1 - r2_log) * (n - 1) / (n - k - 1))
            else:
                adj_r2_log = r2_log

            metrics['log'] = {
                'RMSE': rmse_log,
                'MAE': mae_log,
                'R2': r2_log,
                'Adj R2': adj_r2_log
            }

        return metrics

    def print_metrics(self, metrics, has_target=True):
        """Print metrics in a formatted way"""

        if not has_target:
            print("\n⚠️ Cannot calculate metrics - no target column in test data")
            return

        print("\n" + "="*70)
        print("📊 MODEL PERFORMANCE METRICS")
        print("="*70)

        if 'original' in metrics:
            print("\n🏠 ORIGINAL SCALE (Actual $ amounts):")
            print("-" * 50)
            print(f"  RMSE:          ${metrics['original']['RMSE']:,.2f}")
            print(f"  MAE:           ${metrics['original']['MAE']:,.2f}")
            print(f"  R² Score:      {metrics['original']['R2']:.4f}")
            print(f"  MAPE:          {metrics['original']['MAPE']:.2f}%")
            print(f"  MdAPE:         {metrics['original']['MdAPE']:.2f}%")
            print(f"  Max Error:     ${metrics['original']['Max Error']:,.2f}")

        if 'log' in metrics:
            print("\n📈 LOG SCALE (Training scale):")
            print("-" * 50)
            print(f"  RMSE:          {metrics['log']['RMSE']:.4f}")
            print(f"  MAE:           {metrics['log']['MAE']:.4f}")
            print(f"  R² Score:      {metrics['log']['R2']:.4f}")
            print(f"  Adjusted R²:   {metrics['log']['Adj R2']:.4f}")

    def analyze_errors(self, y_true, y_pred, id_values=None, save_results=True):
        """Detailed error analysis"""

        print("\n" + "="*70)
        print("🔍 DETAILED ERROR ANALYSIS")
        print("="*70)

        errors = y_pred - y_true
        abs_errors = np.abs(errors)

        # Avoid division by zero
        y_true_safe = np.where(y_true == 0, 1e-10, y_true)
        pct_errors = (errors / y_true_safe) * 100
        abs_pct_errors = np.abs(pct_errors)

        # Create results dataframe
        results_df = pd.DataFrame({
            'Actual': y_true,
            'Predicted': y_pred,
            'Error': errors,
            'Abs_Error': abs_errors,
            'Error_%': pct_errors,
            'Abs_Error_%': abs_pct_errors
        })

        if id_values is not None:
            results_df.insert(0, 'Id', id_values.values if hasattr(id_values, 'values') else id_values)

        # Summary statistics
        print("\n📊 Error Distribution:")
        print(f"  Mean Error:      ${errors.mean():,.2f}")
        print(f"  Median Error:    ${np.median(errors):,.2f}")
        print(f"  Std Deviation:   ${errors.std():,.2f}")
        print(f"  Error Range:     ${errors.min():,.2f} to ${errors.max():,.2f}")
        print(f"  Mean Absolute % Error:  {abs_pct_errors.mean():.2f}%")
        print(f"  Median Absolute % Error: {np.median(abs_pct_errors):.2f}%")
        print(f"  90th Percentile Error:   ${np.percentile(abs_errors, 90):,.2f}")

        # Best and worst predictions
        print("\n🏆 Best 5 Predictions (lowest % error):")
        best_idx = abs_pct_errors.nsmallest(5).index
        for i, idx in enumerate(best_idx):
            print(f"  {i+1}. Actual: ${results_df.loc[idx, 'Actual']:,.0f}, "
                  f"Pred: ${results_df.loc[idx, 'Predicted']:,.0f}, "
                  f"Error: {results_df.loc[idx, 'Error_%']:.2f}%")

        print("\n💔 Worst 5 Predictions (highest % error):")
        worst_idx = abs_pct_errors.nlargest(5).index
        for i, idx in enumerate(worst_idx):
            print(f"  {i+1}. Actual: ${results_df.loc[idx, 'Actual']:,.0f}, "
                  f"Pred: ${results_df.loc[idx, 'Predicted']:,.0f}, "
                  f"Error: {results_df.loc[idx, 'Error_%']:.2f}%")

        # Save results
        if save_results:
            output_file = 'test_predictions.csv'
            results_df.to_csv(output_file, index=False)
            print(f"\n💾 Detailed predictions saved to: {output_file}")

        return results_df

    def run_test(self, test_path='data/test.csv', save_predictions=True):
        """Run complete test pipeline"""

        try:
            # Load test data
            df_test = self.load_test_data(test_path)

            # Prepare test data
            X_test, y_test, id_values, has_target = self.prepare_test_data(df_test)

            print(f"\n📊 Test data shape: {X_test.shape}")
            print(f"   Features in test: {X_test.shape[1]}")
            if self.expected_features:
                print(f"   Expected features: {self.expected_features}")

            # Align features with training
            X_test_aligned = self.align_features_with_training(X_test)

            # Make predictions
            predictions, predictions_log = self.predict(X_test_aligned)

            # Calculate metrics if target exists
            if has_target and y_test is not None:
                y_test_log = np.log1p(y_test)

                metrics = self.calculate_metrics(
                    y_true=y_test,
                    y_pred=predictions,
                    y_pred_log=predictions_log,
                    y_true_log=y_test_log,
                    n_features=X_test_aligned.shape[1]
                )
                self.print_metrics(metrics, has_target)

                # Detailed error analysis
                results_df = self.analyze_errors(y_test, predictions, id_values, save_predictions)
            else:
                # Just save predictions
                print(f"\n🤖 Generating predictions for {len(predictions)} samples...")
                submission_df = pd.DataFrame({
                    'Id': id_values if id_values is not None else range(len(predictions)),
                    'Predicted_Price': predictions
                })

                if save_predictions:
                    output_file = 'test_predictions.csv'
                    submission_df.to_csv(output_file, index=False)
                    print(f"\n💾 Predictions saved to: {output_file}")

                print("\n📊 Sample Predictions (first 10):")
                print(submission_df.head(10).to_string(index=False))

            print("\n" + "="*70)
            print("✅ TESTING COMPLETE!")
            print("="*70)

            return predictions, X_test_aligned

        except Exception as e:
            print(f"\n❌ Error during testing: {str(e)}")
            import traceback
            traceback.print_exc()
            return None, None


def quick_test():
    """Simplified test function with no undefined variables"""

    print("\n" + "=" * 50)
    print("QUICK TEST - SIMPLIFIED VERSION")
    print("=" * 50)

    try:
        # Load model
        model_path = config.MODEL_PATH
        print(f"Loading model from: {model_path}")
        model = joblib.load(model_path)

        # Load feature names
        features_path = model_path.replace('.pkl', '_features.pkl')
        if os.path.exists(features_path):
            feature_names = joblib.load(features_path)
            # Ensure feature names are strings
            feature_names = [str(f) for f in feature_names]
            print(f"Loaded {len(feature_names)} feature names")
        else:
            feature_names = None
            print("No feature names found")

        # FIXED: Better path handling for test data
        # First, try the path from config if it exists
        test_path = config.DATA_PATH.replace('train.csv', 'test.csv')

        # If not found, try common locations
        if not os.path.exists(test_path):
            possible_paths = [
                'data/test.csv',
                '../data/test.csv',
                './data/test.csv',
                'test.csv',
                os.path.join(os.path.dirname(config.DATA_PATH), 'test.csv')
            ]

            for path in possible_paths:
                if os.path.exists(path):
                    test_path = path
                    break

        # Final check
        if not os.path.exists(test_path):
            print(f"❌ Test file not found. Tried:")
            print(f"   - {test_path}")
            for path in possible_paths:
                print(f"   - {path}")
            print("\nPlease specify the correct path to test.csv")

            # Ask user for path
            user_path = input("Enter the full path to test.csv: ").strip()
            if os.path.exists(user_path):
                test_path = user_path
            else:
                print(f"❌ File not found at: {user_path}")
                return

        print(f"Loading test data from: {test_path}")
        test_df = pd.read_csv(test_path)
        print(f"Test data shape: {test_df.shape}")

        # Rest of the function remains the same...
        # [Keep all the existing code from here]

        # Save Id for submission
        if 'Id' in test_df.columns:
            ids = test_df['Id'].copy()
            test_df = test_df.drop(columns=['Id'])
        else:
            ids = None

        # Check if target exists
        if 'SalePrice' in test_df.columns:
            y_true = test_df['SalePrice'].copy()
            test_df = test_df.drop(columns=['SalePrice'])
            has_target = True
            print("Target column found - will calculate metrics")
        else:
            y_true = None
            has_target = False
            print("No target column - generating predictions only")

        # Align features if we have feature names
        if feature_names is not None:
            print("\nAligning features with training data...")
            X_aligned = pd.DataFrame(index=range(len(test_df)))

            found = 0
            added = 0

            for feat in feature_names:
                if feat in test_df.columns:
                    X_aligned[feat] = test_df[feat].values
                    found += 1
                else:
                    X_aligned[feat] = 0
                    added += 1

            print(f"Features found: {found}, Features added: {added}")
            print(f"Final shape: {X_aligned.shape}")
            X_test = X_aligned
        else:
            X_test = test_df
            print(f"Using original test features: {X_test.shape}")

        # Make predictions
        print("\nMaking predictions...")
        try:
            # Check if model has n_features_in_ attribute
            model_features = getattr(model, 'n_features_in_', None)
            if model_features and X_test.shape[1] != model_features:
                print(f"Feature count mismatch! Model expects {model_features}, got {X_test.shape[1]}")
                print("Using predict_disable_shape_check=True")
                predictions_log = model.predict(X_test, predict_disable_shape_check=True)
            else:
                predictions_log = model.predict(X_test)

            predictions = np.expm1(predictions_log)
            print(f"✅ Predictions generated for {len(predictions)} samples")
        except Exception as e:
            print(f"Prediction error: {e}")
            return

        # Calculate metrics if we have true values
        if has_target and y_true is not None:
            print("\n" + "=" * 50)
            print("📊 MODEL METRICS")
            print("=" * 50)
        
            rmse = np.sqrt(mean_squared_error(y_true, predictions))
            mae = mean_absolute_error(y_true, predictions)
            r2 = r2_score(y_true, predictions)

            # Avoid division by zero for MAPE
            y_true_safe = np.where(y_true == 0, 1e-10, y_true)
            mape = np.mean(np.abs((y_true - predictions) / y_true_safe)) * 100

            print(f"RMSE: ${rmse:,.2f}")
            print(f"MAE: ${mae:,.2f}")
            print(f"R²: {r2:.4f}")
            print(f"MAPE: {mape:.2f}%")

            # Also calculate log metrics
            y_true_log = np.log1p(y_true)
            rmse_log = np.sqrt(mean_squared_error(y_true_log, predictions_log))
            r2_log = r2_score(y_true_log, predictions_log)

            # Calculate adjusted R²
            n = len(y_true_log)
            k = X_test.shape[1]
            if (n - k - 1) > 0:
                adj_r2_log = 1 - ((1 - r2_log) * (n - 1) / (n - k - 1))
            else:
                adj_r2_log = r2_log

            print(f"\nLog RMSE: {rmse_log:.4f}")
            print(f"Log R²: {r2_log:.4f}")
            print(f"Adjusted R²: {adj_r2_log:.4f}")

        # Save predictions
        print("\nSaving predictions...")
        if ids is not None:
            submission = pd.DataFrame({
                'Id': ids,
                'SalePrice': predictions
            })
        else:
            submission = pd.DataFrame({
                'Predicted_Price': predictions
            })

        output_file = 'test_predictions.csv'
        submission.to_csv(output_file, index=False)
        print(f"✅ Predictions saved to: {output_file}")

        # Show sample
        print("\nSample predictions (first 10):")
        print(submission.head(10))

    except Exception as e:
        print(f"Error in quick test: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main function"""

    print("\n" + "="*60)
    print("HOUSE PRICE PREDICTION - TESTING")
    print("="*60)

    # Ask user which test to run
    print("\nChoose test mode:")
    print("1. Full test with error analysis")
    print("2. Quick test (simpler, recommended)")

    choice = input("\nEnter choice (1 or 2): ").strip()

    if choice == '1':
        try:
            tester = ModelTester()
            tester.run_test(test_path='data/test.csv', save_predictions=True)
        except Exception as e:
            print(f"\n❌ Full test failed: {e}")
            print("\nFalling back to quick test...")
            quick_test()
    else:
        quick_test()


if __name__ == "__main__":
    main()