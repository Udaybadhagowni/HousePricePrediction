"""Preprocessing pipelines for house price prediction"""
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler
from category_encoders import TargetEncoder, BinaryEncoder
from sklearn.base import BaseEstimator, TransformerMixin
import joblib
from config import config


class MissingIndicator(BaseEstimator, TransformerMixin):
    """Add missing indicators for specified columns"""

    def __init__(self, columns=None):
        self.columns = columns if columns else []
        self.indicator_columns = []

    def fit(self, X, y=None):
        # Store which indicator columns will be created
        self.indicator_columns = [f"{col}_missing" for col in self.columns if col in X.columns]
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            if col in X.columns:
                X[f"{col}_missing"] = X[col].isnull().astype(int)
        return X

    def get_feature_names_out(self, input_features=None):
        return list(input_features) + self.indicator_columns if input_features else self.indicator_columns


class FeatureSegregator:
    """Analyze training data and segregate features based on characteristics"""

    def __init__(self, missing_threshold=config.MISSING_THRESHOLD):
        self.missing_threshold = missing_threshold
        self.feature_dict = None

    def fit(self, df):
        """Analyze dataframe and create feature segregation dictionary"""

        # Basic feature type separation
        numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = df.select_dtypes(include=['object', 'category']).columns.tolist()

        # Cardinality based separation
        high_cardinality = [
            col for col in categorical_features
            if df[col].nunique() > config.CARDINALITY_THRESHOLD
        ]
        low_cardinality = [
            col for col in categorical_features
            if col not in high_cardinality
        ]

        # Missing percentage based separation
        missing_percentages = df.isnull().mean() * 100

        high_missing_cat = [
            col for col in categorical_features
            if missing_percentages[col] > self.missing_threshold
        ]

        low_missing_cat = [
            col for col in categorical_features
            if (missing_percentages[col] <= self.missing_threshold) and (missing_percentages[col] > 0)
        ]

        high_missing_num = [
            col for col in numerical_features
            if missing_percentages[col] > self.missing_threshold
        ]

        low_missing_num = [
            col for col in numerical_features
            if (missing_percentages[col] <= self.missing_threshold) and (missing_percentages[col] > 0)
        ]

        # Features with no missing values
        complete_num = [
            col for col in numerical_features
            if missing_percentages[col] == 0
        ]

        complete_cat = [
            col for col in categorical_features
            if missing_percentages[col] == 0
        ]

        self.feature_dict = {
            'numerical': numerical_features,
            'categorical': categorical_features,
            'high_cardinality': high_cardinality,
            'low_cardinality': low_cardinality,
            'high_missing_cat': high_missing_cat,
            'low_missing_cat': low_missing_cat,
            'high_missing_num': high_missing_num,
            'low_missing_num': low_missing_num,
            'complete_num': complete_num,
            'complete_cat': complete_cat
        }

        return self

    def get_feature_dict(self):
        if self.feature_dict is None:
            raise ValueError("Feature segregator not fitted yet. Call fit() first.")
        return self.feature_dict


def create_preprocessing_pipeline(feature_dict):
    """
    Create preprocessing pipeline based on feature segregation
    NOTE: Target encoding should be handled separately before using this pipeline
    This pipeline only handles numerical features and binary encoding for categorical features
    """

    # ===== 1. MISSING INDICATORS =====
    high_missing_all = feature_dict['high_missing_num'] + feature_dict['high_missing_cat']

    # ===== 2. NUMERICAL PIPELINE =====
    numerical_transformers = []

    if feature_dict['low_missing_num']:
        numerical_transformers.append(
            ('num_low',
             Pipeline([
                 ('imputer', SimpleImputer(strategy='median')),
                 ('scaler', StandardScaler())
             ]),
             feature_dict['low_missing_num'])
        )

    if feature_dict['high_missing_num']:
        numerical_transformers.append(
            ('num_high',
             Pipeline([
                 ('imputer', KNNImputer(n_neighbors=5)),
                 ('scaler', StandardScaler())
             ]),
             feature_dict['high_missing_num'])
        )

    if feature_dict['complete_num']:
        numerical_transformers.append(
            ('num_complete',
             Pipeline([
                 ('passthrough', 'passthrough'),
                 ('scaler', StandardScaler())
             ]),
             feature_dict['complete_num'])
        )

    # ===== 3. CATEGORICAL PIPELINE (NO TARGET ENCODING) =====
    categorical_transformers = []

    # Combine ALL categorical features - they will use BinaryEncoding
    # Target encoding is handled separately BEFORE this pipeline
    all_cat_features = (feature_dict['low_missing_cat'] +
                       feature_dict['complete_cat'] +
                       feature_dict['high_missing_cat'])

    if all_cat_features:
        categorical_transformers.append(
            ('cat_all',
             Pipeline([
                 ('imputer', SimpleImputer(strategy='constant', fill_value='MISSING')),
                 ('encoder', BinaryEncoder(handle_missing='value'))
             ]),
             all_cat_features)
        )

    # ===== 4. COMBINE ALL TRANSFORMERS =====
    all_transformers = []

    if high_missing_all:
        all_transformers.append(
            ('indicators',
             MissingIndicator(columns=high_missing_all),
             high_missing_all)
        )

    if numerical_transformers:
        all_transformers.append(
            ('numerical',
             ColumnTransformer(numerical_transformers, remainder='drop'),
             feature_dict['numerical'])
        )

    if categorical_transformers:
        all_transformers.append(
            ('categorical',
             ColumnTransformer(categorical_transformers, remainder='drop'),
             all_cat_features)  # Use all_cat_features here
        )

    # Create FeatureUnion
    transformers_list = []
    for name, transformer, columns in all_transformers:
        selector = ColumnTransformer([(name, transformer, columns)], remainder='drop')
        transformers_list.append((name, selector))

    if transformers_list:
        preprocessor = FeatureUnion(transformers_list)
        return preprocessor
    else:
        return None


def preprocess_with_target_encoding(X_train, X_test, y_train, missing_threshold=config.MISSING_THRESHOLD):
    """
    Complete preprocessing function that handles target encoding correctly

    Parameters:
    - X_train: training features
    - X_test: test features
    - y_train: training target (required for target encoding)
    - missing_threshold: percentage threshold for high missing

    Returns:
    - Processed X_train and X_test
    - Feature segregator object (fitted)
    """

    print("\n" + "="*60)
    print("PREPROCESSING WITH TARGET ENCODING")
    print("="*60)

    # Make copies to avoid modifying originals
    X_train_processed = X_train.copy()
    X_test_processed = X_test.copy()

    # Step 1: Fit feature segregator on training data
    print("\n🔍 Analyzing feature characteristics...")
    segregator = FeatureSegregator(missing_threshold=missing_threshold)
    segregator.fit(X_train)
    feature_dict = segregator.get_feature_dict()

    # Print summary
    print(f"\n📊 Feature Summary:")
    print(f"  - Numerical features: {len(feature_dict['numerical'])}")
    print(f"  - Categorical features: {len(feature_dict['categorical'])}")
    print(f"  - High missing categorical: {len(feature_dict['high_missing_cat'])}")
    print(f"  - Low missing categorical: {len(feature_dict['low_missing_cat'])}")
    print(f"  - High missing numerical: {len(feature_dict['high_missing_num'])}")
    print(f"  - Low missing numerical: {len(feature_dict['low_missing_num'])}")

    # Step 2: Handle high missing categorical features with target encoding
    high_missing_cat = feature_dict['high_missing_cat']

    if high_missing_cat and y_train is not None:
        print(f"\n🎯 Target encoding {len(high_missing_cat)} high-missing categorical features...")

        for col in high_missing_cat:
            # Add missing indicator
            X_train_processed[f'{col}_missing'] = X_train_processed[col].isnull().astype(int)
            X_test_processed[f'{col}_missing'] = X_test_processed[col].isnull().astype(int)

            # Fill missing with placeholder for encoding
            train_series = X_train_processed[col].fillna('MISSING')
            test_series = X_test_processed[col].fillna('MISSING')

            # Create and fit target encoder WITH y_train
            enc = TargetEncoder(handle_missing='value')
            encoded_train = enc.fit_transform(train_series, y_train)
            encoded_test = enc.transform(test_series)

            # Replace original column with encoded values
            X_train_processed[col] = encoded_train
            X_test_processed[col] = encoded_test

        # Apply KNN imputation on the encoded values
        if high_missing_cat:
            print(f"  Applying KNN imputation to target-encoded values...")
            knn_imputer = KNNImputer(n_neighbors=5)
            X_train_processed[high_missing_cat] = knn_imputer.fit_transform(X_train_processed[high_missing_cat])
            X_test_processed[high_missing_cat] = knn_imputer.transform(X_test_processed[high_missing_cat])

    # Step 3: Handle remaining features with the pipeline
    print("\n🔄 Processing remaining features with pipeline...")

    # Create pipeline for remaining features (no target encoding inside)
    pipeline = create_preprocessing_pipeline(feature_dict)

    if pipeline:
        pipeline.fit(X_train_processed)
        X_train_final = pipeline.transform(X_train_processed)
        X_test_final = pipeline.transform(X_test_processed)

        # Convert to DataFrame with column names
        try:
            feature_names = pipeline.get_feature_names_out()
            X_train_final = pd.DataFrame(X_train_final, columns=feature_names)
            X_test_final = pd.DataFrame(X_test_final, columns=feature_names)
        except:
            # Fallback if feature names not available
            X_train_final = pd.DataFrame(X_train_final)
            X_test_final = pd.DataFrame(X_test_final)
            print("  Note: Could not retrieve feature names")
    else:
        X_train_final = X_train_processed
        X_test_final = X_test_processed

    print(f"\n✅ Preprocessing complete!")
    print(f"   Final training shape: {X_train_final.shape}")
    print(f"   Final test shape: {X_test_final.shape}")

    return X_train_final, X_test_final, segregator


def quick_preprocess_for_prediction(X_new, segregator, preprocessor):
    """
    Quick preprocessing for a single prediction
    This function is used during deployment

    Parameters:
    - X_new: single row DataFrame with new house data
    - segregator: fitted FeatureSegregator object
    - preprocessor: fitted preprocessing pipeline

    Returns:
    - Processed features ready for model prediction
    """

    X_processed = X_new.copy()
    feature_dict = segregator.get_feature_dict()

    # Handle high missing categorical (they would have been target encoded during training)
    high_missing_cat = feature_dict['high_missing_cat']

    for col in high_missing_cat:
        if col in X_processed.columns:
            # Add missing indicator
            X_processed[f'{col}_missing'] = X_processed[col].isnull().astype(int)
            # Fill missing with placeholder (will be handled by KNN in pipeline)
            X_processed[col] = X_processed[col].fillna('MISSING')

    # Apply the preprocessor
    X_final = preprocessor.transform(X_processed)

    return X_final


# For backwards compatibility, keep the old function name but point to new one
def simple_preprocess_with_target_encoding(X_train, X_test, y_train, missing_threshold=config.MISSING_THRESHOLD):
    """Backward compatibility function"""
    X_train_proc, X_test_proc, _ = preprocess_with_target_encoding(
        X_train, X_test, y_train, missing_threshold
    )
    return X_train_proc, X_test_proc