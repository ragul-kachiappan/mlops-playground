# Use a lightweight Python image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies (if needed for pyarrow/numpy compilation)
# RUN apt-get update && apt-get install -y build-essential

# Copy requirements first to leverage Docker cache
# We can create a requirements.txt specifically for inference
COPY requirements_inference.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements_inference.txt

# Copy the inference service code
COPY inference_service/ /app/inference_service/

# Copy the necessary shared modules (custom_transformers)
# We need to preserve the structure so imports work
COPY training_pipeline/custom_transformers.py /app/training_pipeline/custom_transformers.py
# Also copy to root if we need direct import fallback
COPY training_pipeline/custom_transformers.py /app/custom_transformers.py

# Copy the mlruns folder so the local model registry is available
# In a real production setup, this would be an S3 bucket or remote server
COPY mlruns/ /app/mlruns/

# Fix absolute paths in MLflow metadata files to match container path
# This replaces the host path (e.g., /home/ragul/...) with /app/mlruns/
# We use a broad find command to sed all meta.yaml files
RUN find /app/mlruns -name "meta.yaml" -exec sed -i 's|file://.*mlruns|file:///app/mlruns|g' {} +

# Expose port
EXPOSE 8000

# Set environment variables
# Ensure python path includes the app root so custom_transformers can be found
ENV PYTHONPATH="${PYTHONPATH}:/app"

# Command to run the service
# We assume the entry point is inference_service.main
CMD ["uvicorn", "inference_service.main:app", "--host", "0.0.0.0", "--port", "8000"]

