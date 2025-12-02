# mlops-playground
Implementation of MLOps for a ML model


docker build -t housing-inference -f inference_service/Dockerfile .

docker run -p 8000:8000 housing-inference

 mlflow ui