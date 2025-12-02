import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import List
from contextlib import asynccontextmanager
import uvicorn
from fastapi.middleware.cors import CORSMiddleware

# Define Input Schema using Pydantic
class HousingFeatures(BaseModel):
    longitude: float = Field(..., example=-122.23)
    latitude: float = Field(..., example=37.88)
    housing_median_age: float = Field(..., example=41.0)
    total_rooms: float = Field(..., example=880.0)
    total_bedrooms: float = Field(..., example=129.0)
    population: float = Field(..., example=322.0)
    households: float = Field(..., example=126.0)
    median_income: float = Field(..., example=8.3252)
    ocean_proximity: str = Field(..., example="NEAR BAY")

class PredictionRequest(BaseModel):
    data: List[HousingFeatures]

# Global variable to hold the loaded model
model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the ML model
    global model
    try:
        # In a real production scenario, you might load from a remote registry (S3/GCS)
        # or use a specific version alias like "Production".
        # For this local setup, we load the latest registered model.
        model_name = "CaliforniaHousingModel"
        
        model_uri = f"models:/{model_name}/latest"
        print(f"Loading model from {model_uri}...")
        model = mlflow.pyfunc.load_model(model_uri)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Attempting fallback to local runs if registry isn't fully available...")
        # Fallback logic could go here, but let's fail hard to ensure setup is correct
        raise e
    
    yield
    
    # Clean up the ML models and release the resources
    model = None
    print("Model unloaded.")

# Initialize FastAPI app
app = FastAPI(title="California Housing Prediction Service", version="1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # For local dev, allow all
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict", response_model=List[float])
async def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert Pydantic objects to DataFrame
        # The pipeline expects a DataFrame with specific column names
        data_dict = [item.dict() for item in request.data]
        df_input = pd.DataFrame(data_dict)
        
        # Predict
        predictions = model.predict(df_input)
        
        # Return list of predictions
        return predictions.tolist()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
