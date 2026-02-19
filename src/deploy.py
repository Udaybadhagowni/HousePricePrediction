"""Deployment utilities for model serving"""
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import json
import requests
from typing import Dict, Any
from config import config


class ModelDeployer:
    """Handle model deployment and testing"""

    def __init__(self, model_path=config.MODEL_PATH):
        self.model_path = Path(model_path)
        self.pipeline = None

    def validate_model(self):
        """Validate that model can be loaded and used"""
        try:
            self.pipeline = joblib.load(self.model_path)
            print("✅ Model validation successful")
            return True
        except Exception as e:
            print(f"❌ Model validation failed: {e}")
            return False

    def create_test_input(self):
        """Create a minimal test input"""
        # Create a dictionary with minimal required fields
        # In reality, you'd want to include all features
        test_input = {
            'OverallQual': 7,
            'GrLivArea': 1500,
            'LotArea': 10000,
            'YearBuilt': 2000,
            'KitchenQual': 'Gd',
            'BsmtQual': 'TA',
            'GarageCars': 2,
            # Add more as needed
        }
        return test_input

    def test_prediction(self):
        """Test making a prediction"""
        if self.pipeline is None:
            self.validate_model()

        test_input = self.create_test_input()
        df = pd.DataFrame([test_input])

        try:
            prediction = self.pipeline.predict(df)[0]
            print(f"✅ Test prediction successful: ${np.expm1(prediction):,.2f}")
            return True
        except Exception as e:
            print(f"❌ Test prediction failed: {e}")
            return False

    def export_model_info(self, output_path='model_info.json'):
        """Export model metadata"""
        if self.pipeline is None:
            self.validate_model()

        # Extract model info
        model = self.pipeline.named_steps['model']

        info = {
            'model_type': type(model).__name__,
            'model_params': model.get_params(),
            'feature_importance': model.feature_importances_.tolist() if hasattr(model,
                                                                                 'feature_importances_') else None,
            'n_features': model.n_features_in_ if hasattr(model, 'n_features_in_') else None,
            'model_path': str(self.model_path),
            'validation_date': pd.Timestamp.now().isoformat()
        }

        with open(output_path, 'w') as f:
            json.dump(info, f, indent=2)

        print(f"✅ Model info exported to {output_path}")
        return info


# Simple prediction script for production
def predict_from_ui(input_dict: Dict[str, Any]) -> float:
    """
    Simple function to predict from UI input
    This is what your production code would call

    Args:
        input_dict: Dictionary with feature values from UI form

    Returns:
        Predicted house price
    """

    # Load model (consider caching this globally in your app)
    model_path = config.MODEL_PATH
    pipeline = joblib.load(model_path)

    # Convert to DataFrame
    df = pd.DataFrame([input_dict])

    # Predict (preprocessing happens automatically!)
    prediction_log = pipeline.predict(df)[0]

    # Convert from log scale
    prediction = np.expm1(prediction_log)

    return prediction


if __name__ == "__main__":
    # Validate deployment
    deployer = ModelDeployer()
    deployer.validate_model()
    deployer.test_prediction()
    deployer.export_model_info()

    print("\n🚀 Model ready for deployment!")
    print("To use in production, call: predict_from_ui(your_ui_dictionary)")