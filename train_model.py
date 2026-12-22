import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

os.makedirs("data", exist_ok=True)
os.makedirs("model", exist_ok=True)

# Crop-wise realistic soil & weather ranges: (N, P, K, temp, humidity, ph, rainfall)
CROP_PROFILES = {
    "Rice":      {"N": (60, 100), "P": (35, 60), "K": (35, 45), "temp": (20, 27), "hum": (80, 85), "ph": (5.5, 7.0), "rain": (180, 300)},
    "Wheat":     {"N": (80, 120), "P": (40, 60), "K": (30, 50), "temp": (12, 22), "hum": (50, 65), "ph": (6.0, 7.5), "rain": (50, 100)},
    "Maize":     {"N": (60, 100), "P": (35, 60), "K": (15, 25), "temp": (18, 27), "hum": (55, 75), "ph": (5.5, 7.0), "rain": (60, 110)},
    "Chickpea":  {"N": (20, 60),  "P": (55, 80), "K": (75, 85), "temp": (17, 22), "hum": (14, 20), "ph": (6.0, 8.0), "rain": (65, 95)},
    "Cotton":    {"N": (100, 140),"P": (35, 60), "K": (15, 25), "temp": (22, 26), "hum": (75, 85), "ph": (5.8, 8.0), "rain": (60, 100)},
    "Sugarcane": {"N": (90, 130), "P": (45, 70), "K": (40, 60), "temp": (21, 30), "hum": (65, 80), "ph": (6.0, 7.5), "rain": (100, 170)},
    "Mustard":   {"N": (50, 90),  "P": (30, 50), "K": (20, 40), "temp": (10, 20), "hum": (40, 60), "ph": (6.0, 7.5), "rain": (30, 70)},
    "Potato":    {"N": (70, 110), "P": (50, 75), "K": (50, 75), "temp": (15, 24), "hum": (70, 85), "ph": (5.0, 6.5), "rain": (50, 90)},
}

def generate_dataset(samples_per_crop=120):
    rng = np.random.default_rng(42)
    rows = []
    for crop, p in CROP_PROFILES.items():
        for _ in range(samples_per_crop):
            rows.append({
                "N": round(rng.uniform(*p["N"]), 1),
                "P": round(rng.uniform(*p["P"]), 1),
                "K": round(rng.uniform(*p["K"]), 1),
                "temperature": round(rng.uniform(*p["temp"]), 2),
                "humidity": round(rng.uniform(*p["hum"]), 2),
                "ph": round(rng.uniform(*p["ph"]), 2),
                "rainfall": round(rng.uniform(*p["rain"]), 2),
                "label": crop,
            })
    df = pd.DataFrame(rows)
    df.to_csv("data/crop_data.csv", index=False)
    print(f"Dataset saved: data/crop_data.csv ({len(df)} rows)")
    return df

def train_and_save_model():
    df = generate_dataset()
    X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc * 100:.2f}%")

    with open("model/crop_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Model saved: model/crop_model.pkl")

if __name__ == "__main__":
    train_and_save_model()