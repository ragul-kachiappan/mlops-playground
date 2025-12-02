import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel
import joblib
import argparse
import os

# Import custom transformers
# Note: We use a try/except block to handle different execution contexts (script vs module).
# However, for pickling to work consistently, we need to ensure the module name matches
# what will be expected during loading.
import sys

# Add the current directory to path to allow direct import if running as script
if str(Path(__file__).parent) not in sys.path:
    sys.path.append(str(Path(__file__).parent))

from custom_transformers import ClusterSimilarity, ratio_pipeline

# --- Main Data Processing Function ---

def load_housing_data(housing_path):
    return pd.read_csv(Path(housing_path))

def prepare_data(input_file, output_dir, test_size=0.2, random_state=42):
    """
    Loads data, splits it, creates the preprocessing pipeline, fits it,
    and saves the processed data and the pipeline.
    """
    print(f"Loading data from {input_file}...")
    housing = load_housing_data(input_file)
    
    # 1. Create income category for stratified splitting
    print("Creating income category for stratified splitting...")
    housing["income_cat"] = pd.cut(housing["median_income"],
                                   bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                                   labels=[1, 2, 3, 4, 5])
    
    # 2. Stratified Split
    print("Splitting data...")
    split = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    for train_index, test_index in split.split(housing, housing["income_cat"]):
        strat_train_set = housing.iloc[train_index]
        strat_test_set = housing.iloc[test_index]
    
    # 3. Drop income_cat
    for set_ in (strat_train_set, strat_test_set):
        set_.drop("income_cat", axis=1, inplace=True)
        
    # 4. Separate predictors and labels
    print("Separating labels...")
    housing_train = strat_train_set.drop("median_house_value", axis=1)
    housing_labels = strat_train_set["median_house_value"].copy()
    
    housing_test = strat_test_set.drop("median_house_value", axis=1)
    housing_test_labels = strat_test_set["median_house_value"].copy()

    # 5. Define Pipeline
    print("Defining preprocessing pipeline...")
    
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
    
    # 6. Fit and Transform
    print("Fitting pipeline and transforming training data...")
    housing_prepared = preprocessing.fit_transform(housing_train)
    
    print("Transforming test data...")
    housing_test_prepared = preprocessing.transform(housing_test)
    
    # 7. Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Saving results to {output_path}...")
    
    # Save feature names
    feature_names = preprocessing.get_feature_names_out()

    # Convert arrays to Pandas DataFrames with column names
    df_train = pd.DataFrame(housing_prepared, columns=feature_names)
    df_test = pd.DataFrame(housing_test_prepared, columns=feature_names)
    
    # Save as Parquet
    print("Saving data to Parquet...")
    df_train.to_parquet(output_path / "train.parquet", index=False)
    df_test.to_parquet(output_path / "test.parquet", index=False)
    
    # Save labels (y) - also as DataFrame for consistency or keep as npy/series?
    # Let's save as parquet for consistency
    pd.DataFrame(housing_labels).to_parquet(output_path / "train_labels.parquet", index=False)
    pd.DataFrame(housing_test_labels).to_parquet(output_path / "test_labels.parquet", index=False)
    
    # Save pipeline
    print("Saving pipeline...")
    joblib.dump(preprocessing, output_path / "preprocessing_pipeline.pkl")
    
    print("Done!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess housing data.")
    parser.add_argument("--input-file", default="housing/housing.csv", help="Path to raw housing.csv")
    parser.add_argument("--output-dir", default="processed_data", help="Directory to save processed data")
    args = parser.parse_args()
    
    prepare_data(args.input_file, args.output_dir)
