"""Simple prediction service for house price prediction"""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from config import config


class HousePricePredictor:
    """Simple predictor that uses the complete pipeline"""

    def __init__(self, pipeline_path=None):
        """Load the complete pipeline"""
        if pipeline_path is None:
            self.pipeline_path = config.MODEL_PATH.replace('.pkl', '_complete_pipeline.pkl')
        else:
            self.pipeline_path = pipeline_path

        self.pipeline = None
        self.load_pipeline()

    def load_pipeline(self):
        """Load the complete pipeline"""
        if not Path(self.pipeline_path).exists():
            raise FileNotFoundError(f"Pipeline not found at {self.pipeline_path}")

        print(f"📦 Loading pipeline from {self.pipeline_path}...")
        self.pipeline = joblib.load(self.pipeline_path)
        print("✅ Pipeline loaded successfully!")

    def _ensure_numeric(self, X):
        """
        Force the output to be numeric
        This is a hack to fix the pipeline's output
        """
        if isinstance(X, np.ndarray):
            # Try to convert to float, replacing non-numeric with NaN
            try:
                X_numeric = X.astype(np.float64)
                print(f"   ✅ Converted array to float64")
                return X_numeric
            except:
                # If direct conversion fails, do column-by-column
                print(f"   ⚠️ Direct conversion failed, trying column-by-column...")
                X_numeric = np.zeros_like(X, dtype=np.float64)
                for i in range(X.shape[1]):
                    try:
                        col = X[:, i]
                        # Try to convert to float
                        X_numeric[:, i] = col.astype(np.float64)
                    except:
                        # If conversion fails, fill with 0
                        X_numeric[:, i] = 0
                print(f"   ✅ Converted array to float64 with fallbacks")
                return X_numeric
        elif isinstance(X, pd.DataFrame):
            # Convert DataFrame to numeric, coercing errors to NaN
            X_numeric = X.apply(pd.to_numeric, errors='coerce').fillna(0)
            print(f"   ✅ Converted DataFrame to numeric")
            return X_numeric.values
        else:
            return X

    def predict(self, user_input):
        """
        Make prediction for a single house

        Args:
            user_input: Dictionary with feature names and values from UI
                       OR a single row DataFrame

        Returns:
            Predicted price
        """
        # If input is already a DataFrame with one row, use it directly
        if isinstance(user_input, pd.DataFrame):
            if user_input.shape[0] == 1:
                df = user_input.copy()  # Make a copy to avoid modifying original
            else:
                raise ValueError(f"Expected 1 row, got {user_input.shape[0]} rows")
        else:
            # Convert dictionary to DataFrame
            df = pd.DataFrame([user_input])

        # CRITICAL: Drop columns that are not features
        # Drop Id column if it exists (it's an identifier, not a feature)
        if 'Id' in df.columns:
            print(f"   Dropping 'Id' column")
            df = df.drop(columns=['Id'])

        # Drop SalePrice column if it exists (it's the target, not a feature)
        if 'SalePrice' in df.columns:
            print(f"   Dropping 'SalePrice' column")
            df = df.drop(columns=['SalePrice'])

        print(f"\n📋 Input shape after cleaning: {df.shape}")
        print(f"   Features: {list(df.columns[:5])}...")
        print(f"   Data types: {df.dtypes.value_counts().to_dict()}")

        # Predict - pipeline handles ALL preprocessing automatically!
        try:
            # First, get the preprocessor output
            if hasattr(self.pipeline, 'named_steps') and 'preprocessor' in self.pipeline.named_steps:
                preprocessor = self.pipeline.named_steps['preprocessor']
                print(f"\n🔄 Running preprocessor...")
                X_transformed = preprocessor.transform(df)
                print(f"   Preprocessor output shape: {X_transformed.shape}")
                print(f"   Preprocessor output type: {type(X_transformed)}")

                if isinstance(X_transformed, np.ndarray):
                    print(f"   Preprocessor output dtype: {X_transformed.dtype}")
                    if X_transformed.dtype == object:
                        print(f"   ⚠️ Preprocessor returned object array - forcing numeric conversion")
                        X_transformed = self._ensure_numeric(X_transformed)

                # Now run through model
                print(f"\n🔄 Running model...")
                model = self.pipeline.named_steps['model']
                prediction_log = model.predict(X_transformed)[0]
            else:
                # Fallback to full pipeline
                print(f"\n🔄 Running full pipeline...")
                prediction_log = self.pipeline.predict(df)[0]

            # Convert from log scale
            prediction = float(np.expm1(prediction_log))

            return round(prediction, 2)

        except Exception as e:
            print(f"❌ Prediction failed: {e}")
            import traceback
            traceback.print_exc()
            raise e

    def inspect_pipeline(self, test_row=None):
        """Inspect what's inside the pipeline"""
        print("\n" + "="*60)
        print("🔍 PIPELINE INSPECTION")
        print("="*60)

        # Check pipeline steps
        print(f"\n📌 Pipeline steps: {list(self.pipeline.named_steps.keys())}")

        # Check if preprocessor exists
        if 'preprocessor' in self.pipeline.named_steps:
            preprocessor = self.pipeline.named_steps['preprocessor']
            print(f"\n📌 Preprocessor type: {type(preprocessor).__name__}")

        # Try a test transform if test data is provided
        if test_row is not None:
            print(f"\n" + "="*60)
            print("🧪 TESTING PREPROCESSOR ON SAMPLE DATA")
            print("="*60)

            try:
                # Make a copy of the test row
                test_sample = test_row.copy()
                print(f"\n📌 Original test row shape: {test_sample.shape}")

                # Drop Id and SalePrice if they exist
                if 'Id' in test_sample.columns:
                    test_sample = test_sample.drop(columns=['Id'])
                    print(f"📌 Dropped 'Id' column")
                if 'SalePrice' in test_sample.columns:
                    test_sample = test_sample.drop(columns=['SalePrice'])
                    print(f"📌 Dropped 'SalePrice' column")

                print(f"\n📌 Input to preprocessor:")
                print(f"   Shape: {test_sample.shape}")
                print(f"   Data types: {test_sample.dtypes.value_counts().to_dict()}")

                # Transform through preprocessor only
                print(f"\n🔄 Calling preprocessor.transform()...")
                preprocessor = self.pipeline.named_steps['preprocessor']
                transformed = preprocessor.transform(test_sample)

                print(f"\n✅ Preprocessor transform successful!")
                print(f"   Output shape: {transformed.shape}")
                print(f"   Output type: {type(transformed)}")

                if isinstance(transformed, np.ndarray):
                    print(f"   Output dtype: {transformed.dtype}")
                    print(f"   First 5 values: {transformed[0][:5]}")

                    # Force numeric conversion
                    print(f"\n🔄 Forcing numeric conversion...")
                    transformed_numeric = self._ensure_numeric(transformed)
                    print(f"   New dtype: {transformed_numeric.dtype}")
                    print(f"   First 5 values: {transformed_numeric[0][:5]}")

                    # Now test model
                    print(f"\n🔄 Testing model with numeric input...")
                    model = self.pipeline.named_steps['model']
                    prediction_log = model.predict(transformed_numeric)[0]
                    prediction = float(np.expm1(prediction_log))
                    print(f"✅ Model prediction successful!")
                    print(f"   Predicted price: ${prediction:,.2f}")

            except Exception as e:
                print(f"❌ Test failed: {e}")
                import traceback
                traceback.print_exc()


# Simple usage examples
if __name__ == "__main__":
    # Load predictor
    predictor = HousePricePredictor()

    # Load test data for inspection and prediction
    try:
        df_test = pd.read_csv(config.TEST_DATA_PATH)
        print(f"\n📂 Loaded test data: {df_test.shape}")

        # Get first row for testing
        test_row = df_test.iloc[[0]].copy()

        # First, inspect the pipeline
        predictor.inspect_pipeline(test_row)

        # Then try prediction
        print("\n" + "="*60)
        print("🚀 ATTEMPTING PREDICTION")
        print("="*60)

        price = predictor.predict(test_row)

        print(f"\n🏠 Predicted Price: ${price:,.2f}")

        # Show actual price if available
        if 'SalePrice' in test_row.columns:
            actual = test_row['SalePrice'].values[0]
            print(f"📊 Actual Price: ${actual:,.2f}")
            print(f"📈 Difference: ${abs(price - actual):,.2f}")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()