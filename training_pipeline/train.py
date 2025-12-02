import argparse
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline
import mlflow
import mlflow.sklearn
import sys

# Add the current directory (or the training_pipeline directory) to sys.path
# This ensures that 'custom_transformers' can be imported as a top-level module,
# matching how it was likely imported during preprocessing.
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.append(str(current_dir))

from custom_transformers import ClusterSimilarity, column_ratio, ratio_name

def train(data_dir, n_estimators, max_features):
    data_path = Path(data_dir)
    
    print(f"Loading data from {data_path}...")
    # Read Parquet files
    X_train = pd.read_parquet(data_path / "train.parquet")
    y_train = pd.read_parquet(data_path / "train_labels.parquet").values.ravel()
    X_test = pd.read_parquet(data_path / "test.parquet")
    y_test = pd.read_parquet(data_path / "test_labels.parquet").values.ravel()

    # Start MLflow Run
    mlflow.set_experiment("housing_prediction")
    
    with mlflow.start_run():
        print("Training model...")
        # Log Hyperparameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_features", max_features)
        
        model = RandomForestRegressor(
            n_estimators=n_estimators, 
            max_features=max_features, 
            random_state=42
        )
        model.fit(X_train, y_train)
        
        # Evaluate
        predictions = model.predict(X_test)
        rmse = root_mean_squared_error(y_test, predictions)
        print(f"Test RMSE: {rmse}")
        
        # Log Metrics
        mlflow.log_metric("rmse", rmse)
        
        # --- Combine Preprocessing + Model for Inference ---
        print("Loading preprocessing pipeline to bundle...")
        preprocessing_pipeline = joblib.load(data_path / "preprocessing_pipeline.pkl")
        
        final_pipeline = Pipeline([
            ('preprocessing', preprocessing_pipeline),
            ('model', model)
        ])
        
        # Log the full pipeline as a model artifact
        print("Logging model to MLflow...")
        
        # Create input example without the target column
        input_example = pd.read_csv("housing/housing.csv").iloc[:5]
        if "median_house_value" in input_example.columns:
            input_example = input_example.drop("median_house_value", axis=1)
            
        mlflow.sklearn.log_model(
            final_pipeline, 
            "model",
            input_example=input_example, 
            registered_model_name="CaliforniaHousingModel"
        )
        
        print("Training complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="processed_data", help="Directory with train.parquet, etc.")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-features", type=int, default=10)
    
    args = parser.parse_args()
    
    train(args.data_dir, args.n_estimators, args.max_features)

