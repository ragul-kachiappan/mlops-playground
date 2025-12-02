import argparse
import joblib
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline
import sys

# Add the current directory (or the training_pipeline directory) to sys.path
# This ensures that 'custom_transformers' can be imported as a top-level module,
# matching how it was likely imported during preprocessing.
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.append(str(current_dir))

from custom_transformers import ClusterSimilarity, column_ratio, ratio_name

def train_simple(data_dir, n_estimators, max_features):
    data_path = Path(data_dir)
    output_dir = current_dir  # Save in same directory as script
    
    print(f"Loading data from {data_path}...")
    # Read Parquet files
    X_train = pd.read_parquet(data_path / "train.parquet")
    y_train = pd.read_parquet(data_path / "train_labels.parquet").values.ravel()
    X_test = pd.read_parquet(data_path / "test.parquet")
    y_test = pd.read_parquet(data_path / "test_labels.parquet").values.ravel()

    print("Training model...")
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
    
    # --- Combine Preprocessing + Model for Inference ---
    print("Loading preprocessing pipeline to bundle...")
    preprocessing_pipeline = joblib.load(data_path / "preprocessing_pipeline.pkl")
    
    final_pipeline = Pipeline([
        ('preprocessing', preprocessing_pipeline),
        ('model', model)
    ])
    
    # Save the model as model.pkl in the same directory
    output_file = output_dir / "model.pkl"
    print(f"Saving model to {output_file}...")
    joblib.dump(final_pipeline, output_file)
    
    print("Training complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="processed_data", help="Directory with train.parquet, etc.")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-features", type=int, default=10)
    
    args = parser.parse_args()
    
    train_simple(args.data_dir, args.n_estimators, args.max_features)

