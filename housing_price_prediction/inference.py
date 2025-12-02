import argparse
import joblib
import pandas as pd
import sys
from pathlib import Path

# Add current directory to sys.path to allow importing custom_transformers
current_dir = Path(__file__).parent
if str(current_dir) not in sys.path:
    sys.path.append(str(current_dir))

try:
    from custom_transformers import ClusterSimilarity, ratio_pipeline
except ImportError:
    print("Error: Could not import custom_transformers. Ensure you are running this script from the correct directory.")
    sys.exit(1)

def predict(model_path, input_data):
    print(f"Loading model from {model_path}...")
    try:
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}. Did you run train_simple.py?")
        return

    # Create DataFrame from input dictionary
    df = pd.DataFrame([input_data])
    
    print("\nInput Data:")
    print(df.T)

    try:
        prediction = model.predict(df)
        print(f"\nPredicted Median House Value: ${prediction[0]:,.2f}")
    except Exception as e:
        print(f"\nError during prediction: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict housing prices using a trained model.")
    parser.add_argument("--model-path", default="model.pkl", help="Path to the trained model.pkl")
    
    # Input arguments matching the dataset columns
    parser.add_argument("--longitude", type=float, default=-122.23, help="Longitude")
    parser.add_argument("--latitude", type=float, default=37.88, help="Latitude")
    parser.add_argument("--housing_median_age", type=float, default=41.0, help="Housing Median Age")
    parser.add_argument("--total_rooms", type=float, default=880.0, help="Total Rooms")
    parser.add_argument("--total_bedrooms", type=float, default=129.0, help="Total Bedrooms")
    parser.add_argument("--population", type=float, default=322.0, help="Population")
    parser.add_argument("--households", type=float, default=126.0, help="Households")
    parser.add_argument("--median_income", type=float, default=8.3252, help="Median Income (in tens of thousands)")
    parser.add_argument("--ocean_proximity", type=str, default="NEAR BAY", help="Ocean Proximity (<1H OCEAN, INLAND, NEAR OCEAN, NEAR BAY, ISLAND)")

    args = parser.parse_args()
    
    # Construct input data dictionary
    input_data = {
        "longitude": args.longitude,
        "latitude": args.latitude,
        "housing_median_age": args.housing_median_age,
        "total_rooms": args.total_rooms,
        "total_bedrooms": args.total_bedrooms,
        "population": args.population,
        "households": args.households,
        "median_income": args.median_income,
        "ocean_proximity": args.ocean_proximity
    }
    
    # Resolve model path relative to script
    script_dir = Path(__file__).parent
    model_path = script_dir / args.model_path

    predict(model_path, input_data)

