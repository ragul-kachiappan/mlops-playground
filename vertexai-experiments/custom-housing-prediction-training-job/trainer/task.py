import argparse
import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from google.cloud import storage

# Import custom transformers
# Try/except to handle running as module or script
try:
    from .custom_transformers import ClusterSimilarity, ratio_pipeline
except ImportError:
    from custom_transformers import ClusterSimilarity, ratio_pipeline

def download_data(bucket_name, source_blob_name, destination_file_name):
    """Downloads a blob from the bucket."""
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(source_blob_name)
    blob.download_to_filename(destination_file_name)
    print(f"Downloaded {source_blob_name} to {destination_file_name}.")

def upload_model(model, artifact_uri, model_filename="model.joblib"):
    """Uploads the model to GCS."""
    # Save locally first
    joblib.dump(model, model_filename)
    
    # Upload to GCS
    if artifact_uri.startswith("gs://"):
        parts = artifact_uri[5:].split("/")
        bucket_name = parts[0]
        blob_path = "/".join(parts[1:]) + "/" + model_filename
        # Remove double slashes if any
        blob_path = blob_path.replace("//", "/")
        
        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(blob_path)
        blob.upload_from_filename(model_filename)
        print(f"Uploaded {model_filename} to gs://{bucket_name}/{blob_path}")
    else:
        # Assume local path
        os.makedirs(artifact_uri, exist_ok=True)
        target_path = os.path.join(artifact_uri, model_filename)
        joblib.dump(model, target_path)
        print(f"Saved model to {target_path}")

def get_preprocessing_pipeline(random_state=42):
    """Defines the preprocessing pipeline."""
    
    cat_pipeline = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"))
    
    log_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log, feature_names_out="one-to-one"),
        StandardScaler())
    
    cluster_simil = ClusterSimilarity(n_clusters=10, gamma=1., random_state=random_state)
    
    default_num_pipeline = make_pipeline(SimpleImputer(strategy="median"),
                                         StandardScaler())
    
    preprocessing = ColumnTransformer([
            ("bedrooms", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
            ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
            ("people_per_house", ratio_pipeline(), ["population", "households"]),
            ("log", log_pipeline, ["total_bedrooms", "total_rooms", "population",
                                   "households", "median_income"]),
            ("geo", cluster_simil, ["latitude", "longitude"]),
            ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
        ],
        remainder=default_num_pipeline) # housing_median_age
        
    return preprocessing

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', dest='model_dir',
                        default=os.getenv('AIP_MODEL_DIR'), type=str, help='Model dir.')
    parser.add_argument('--dataset-uri', dest='dataset_uri', type=str, 
                        help='GCS URI of the housing.csv file')
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-features", type=int, default=10)
    
    args = parser.parse_args()
    
    print(f"Python Version = {sys.version}")
    print(f"Model Dir: {args.model_dir}")
    print(f"Dataset URI: {args.dataset_uri}")

    # 1. Download Data
    local_data_file = "housing.csv"
    if args.dataset_uri.startswith("gs://"):
        parts = args.dataset_uri[5:].split("/")
        bucket_name = parts[0]
        blob_name = "/".join(parts[1:])
        download_data(bucket_name, blob_name, local_data_file)
    else:
        # Assume local path for testing
        local_data_file = args.dataset_uri

    housing = pd.read_csv(local_data_file)
    
    # 2. Prepare Data (Stratified Split)
    housing["income_cat"] = pd.cut(housing["median_income"],
                                   bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                   labels=[1, 2, 3, 4, 5])
    
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_index, test_index in split.split(housing, housing["income_cat"]):
        strat_train_set = housing.iloc[train_index]
        strat_test_set = housing.iloc[test_index]
        
    for set_ in (strat_train_set, strat_test_set):
        set_.drop("income_cat", axis=1, inplace=True)
        
    housing_train = strat_train_set.drop("median_house_value", axis=1)
    housing_labels = strat_train_set["median_house_value"].copy()
    
    housing_test = strat_test_set.drop("median_house_value", axis=1)
    housing_test_labels = strat_test_set["median_house_value"].copy()

    # 3. Create Pipeline and Train
    preprocessing = get_preprocessing_pipeline()
    
    model = RandomForestRegressor(
        n_estimators=args.n_estimators, 
        max_features=args.max_features, 
        random_state=42
    )
    
    final_pipeline = Pipeline([
        ('preprocessing', preprocessing),
        ('model', model)
    ])
    
    final_pipeline.fit(housing_train, housing_labels)
    
    # 4. Evaluate
    predictions = final_pipeline.predict(housing_test)
    rmse = root_mean_squared_error(housing_test_labels, predictions)
    
    # 5. Save Model
    upload_model(final_pipeline, args.model_dir, "model.joblib")
    

if __name__ == "__main__":
    main()

