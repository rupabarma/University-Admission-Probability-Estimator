from flask import Flask, render_template, request, jsonify
import pickle
import torch
import numpy as np
from model import ANN
from model import X_train
import joblib

app = Flask(__name__)

# load model
model = ANN(X_train.shape[1])
model.load_state_dict(torch.load("ann_model.pth", map_location=torch.device("cpu")))
model.eval()

scaler = joblib.load("scaler.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods= ["POST"])
def predict():
    try:
        GRE_Score = int(request.form["GRE_Score"])
        TOEFL_Score = int(request.form["TOEFL_Score"])
        University_Rating = int(request.form["University_Rating"])
        SOP = float(request.form["SOP"])
        LOR = float(request.form["LOR"])
        CGPA = float(request.form["CGPA"])
        Research = int(request.form["Research"])

        features = [[GRE_Score, TOEFL_Score, University_Rating, SOP, LOR, CGPA, Research]]
        features = scaler.transform(features)

        with torch.no_grad():
            features_tensor = torch.tensor(features, dtype=torch.float32)
            prediction = model(features_tensor)
            prediction = prediction.item()
        return render_template('index.html', result = round(prediction, 2))
    
    except Exception as e:
        return render_template('index.html', result = f"Error: {e}")

if __name__ == '__main__':
    app.run(debug=True)