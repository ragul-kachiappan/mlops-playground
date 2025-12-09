import setuptools

setuptools.setup(
    name="custom-housing-prediction-training-job",
    version="0.1",
    install_requires=[
        "pandas",
        "scikit-learn",
        "google-cloud-storage",
        "numpy",
        "joblib"
    ],
    packages=setuptools.find_packages(),
    include_package_data=True,
    description="Custom training job for housing price prediction on Vertex AI"
)
