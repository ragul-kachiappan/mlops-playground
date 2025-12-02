# Housing Price Prediction (MLOps Starter Kit)

This directory contains a self-contained machine learning project for predicting California housing prices. It is designed as a starting point for learning MLOps concepts.

## Project Structure

*   **`housing/`**: Contains the raw dataset (`housing.csv`).
*   **`preprocessing.py`**: Script to clean, split, and transform the raw data. Generates processed Parquet files and the transformation pipeline.
*   **`train_simple.py`**: script to train a Random Forest model and save it as `model.pkl`.
*   **`inference.py`**: A command-line tool to load the trained model and make predictions on new data.
*   **`custom_transformers.py`**: Shared code for custom Scikit-Learn transformers (e.g., `ClusterSimilarity`).
*   **`processed_data/`**: (Generated) Directory where processed data and pipeline artifacts are stored.

## Setup

1.  **Install Dependencies**:
    It is recommended to use a virtual environment.
    ```bash
    pip install -r requirements.txt
    ```

## Workflow

### 1. Data Preparation
Run the preprocessing script to convert the raw CSV into trainable datasets. This handles missing values, feature scaling, and feature engineering.

```bash
python preprocessing.py
```
*Output: Creates `processed_data/` directory containing `train.parquet`, `test.parquet`, and `preprocessing_pipeline.pkl`.*

### 2. Model Training
Train the Random Forest model using the processed data.

```bash
python train_simple.py
```
*Output: Saves the trained model (bundled with the preprocessing pipeline) to `model.pkl` in this directory.*

### 3. Inference (Testing)
Test your model by making predictions via the command line.

**Run with default values:**
```bash
python inference.py
```

**Run with custom values:**
```bash
python inference.py --median_income 8.5 --total_rooms 2000 --population 500 --ocean_proximity "NEAR OCEAN"
```
