import os
import pickle
import numpy as np
import requests
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from google import genai

load_dotenv()

app = Flask(__name__)

# Load trained ML model
MODEL_PATH = os.path.join("model", "crop_model.pkl")
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "").strip()

client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/weather", methods=["GET"])
def get_weather():
    city = request.args.get("city", "Ranchi").strip()
    try:
        # 1. City naam se latitude & longitude nikalo (Free, no key)
        geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"
        geo_res = requests.get(geo_url, timeout=8).json()

        if "results" not in geo_res or len(geo_res["results"]) == 0:
            return jsonify({"error": f"City '{city}' not found"}), 404

        lat = geo_res["results"][0]["latitude"]
        lon = geo_res["results"][0]["longitude"]
        city_name = geo_res["results"][0]["name"]

        # 2. Live weather fetch karo (Free, no key)
        w_url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&current=temperature_2m,relative_humidity_2m,weather_code"
        )
        w_res = requests.get(w_url, timeout=8).json()
        current = w_res["current"]

        # Weather code ko readable text mein badlo
        w_code = current.get("weather_code", 0)
        weather_map = {
            0: "Clear Sky",
            1: "Mainly Clear",
            2: "Partly Cloudy",
            3: "Overcast",
            45: "Foggy",
            61: "Light Rain",
            63: "Moderate Rain",
            65: "Heavy Rain",
            80: "Rain Showers",
            95: "Thunderstorm",
        }
        description = weather_map.get(w_code, "Fair Weather")

        return jsonify({
            "city": city_name,
            "temperature": round(current["temperature_2m"], 1),
            "humidity": current["relative_humidity_2m"],
            "description": description,
            "demo": False
        })
    except Exception as e:
        return jsonify({"error": f"Weather fetch failed: {str(e)}"}), 500

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        features = np.array([[
            float(data["N"]),
            float(data["P"]),
            float(data["K"]),
            float(data["temperature"]),
            float(data["humidity"]),
            float(data["ph"]),
            float(data["rainfall"]),
        ]])

        probs = model.predict_proba(features)[0]
        classes = model.classes_
        top_indices = np.argsort(probs)[::-1][:3]

        recommendations = [
            {
                "crop": classes[i],
                "confidence": round(float(probs[i]) * 100, 1)
            }
            for i in top_indices
        ]

        return jsonify({
            "best_crop": recommendations[0]["crop"],
            "recommendations": recommendations
        })
    except Exception as e:
        return jsonify({"error": f"Invalid input: {str(e)}"}), 400


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    question = data.get("message", "").strip()
    crop = data.get("crop", "general crops")
    weather = data.get("weather", "normal weather")

    if not question:
        return jsonify({"error": "Message cannot be empty"}), 400

    if not client:
        return jsonify({
            "reply": (
                f"Demo Mode: '{crop}' ke liye {weather} mein mitti ki nami aur "
                "balanced NPK khad ka dhyan rakhein. Real AI responses ke liye "
                ".env file mein GEMINI_API_KEY add karein."
            )
        })

    prompt = (
        f"You are Agri-AI, a helpful Indian agricultural advisor. "
        f"Context: Recommended Crop = {crop}, Current Weather = {weather}. "
        f"Answer the farmer's question clearly and practically in the same language "
        f"they used (Hindi, Hinglish, or English). Keep it concise and actionable.\n\n"
        f"Question: {question}"
    )

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )
        return jsonify({"reply": response.text})
    except Exception as e:
        return jsonify({"error": f"AI error: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=True)