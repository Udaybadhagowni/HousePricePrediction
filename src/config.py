# config.py
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    # Get the project root directory
    PROJECT_ROOT = Path(__file__).parent.parent  # Goes up one level from src/

    # Define paths relative to project root
    DATA_PATH: str = str(PROJECT_ROOT / 'data' / 'train.csv')
    TEST_DATA_PATH:str = str(PROJECT_ROOT / 'data' / 'test.csv')
    MODEL_PATH: str = str(PROJECT_ROOT / 'models' / 'house_price_model.pkl')

    # If train.csv is in the src folder itself:
    # DATA_PATH: str = str(PROJECT_ROOT / 'src' / 'train.csv')

    MISSING_THRESHOLD: float = 10.0
    CARDINALITY_THRESHOLD: int = 10
    RANDOM_STATE: int = 42
    TEST_SIZE: float = 0.2
    VALIDATION_SIZE: float = 0.1
    OPTUNA_N_TRIALS: int = 100
    OPTUNA_TIMEOUT: int = 3600

config = Config()