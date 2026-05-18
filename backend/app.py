# app.py
from fastapi import FastAPI
from train_model import train_logistic, train_knn, train_svm
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

app = FastAPI()

@app.get("/")
def root():
    return {"message": "Welcome to ML FastAPI backend!"}

@app.get("/train/{model_name}")
def train_model(model_name: str):
    data = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42
    )

    if model_name == "logistic":
        acc = train_logistic(X_train, y_train, X_test, y_test)
    elif model_name == "knn":
        acc = train_knn(X_train, y_train, X_test, y_test)
    elif model_name == "svm":
        acc = train_svm(X_train, y_train, X_test, y_test)
    else:
        return {"error": "Model not supported"}

    return {"model": model_name, "accuracy": acc}
