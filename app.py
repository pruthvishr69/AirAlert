import os
from fastapi import FastAPI
from src.loader import load_wide_hourly
from src.prepare import build_table, clean, add_features, feature_names, training_rows, load_weather
from src.train import time_split, train_model
from src.replay import pick_window, replay
from src.decide import DISCLAIMER

app = FastAPI(title="AirAlert AQI Spike Early Warning API")

@app.on_event("startup")
def startup_event():
    # Update these filenames if your CSVs are named differently (e.g., "hebbal.csv")
    aqi_path = os.getenv("AQI_CSV", "tests/synth_wide.csv")
    weather_path = os.getenv("WEATHER_CSV", "tests/synth_weather.csv")
    
    raw = load_wide_hourly(aqi_path)
    weather = load_weather(weather_path) if os.path.exists(weather_path) else None
    table = clean(build_table(raw, weather))
    d = add_features(table)
    
    app.state.features = feature_names(d)
    rows = training_rows(d)
    train, test, _ = time_split(rows)
    app.state.model = train_model(train, app.state.features)
    app.state.test = test

@app.get("/")
def health_check():
    return {"status": "live", "disclaimer": DISCLAIMER}

@app.get("/replay")
def run_live_replay():
    window = pick_window(app.state.test)
    rows, stats = replay(app.state.model, window, app.state.features, verbose=False)
    
    formatted_rows = [
        {"timestamp": str(ts), "aqi": aqi, "spike_prob": round(prob, 3), "tier": tr}
        for ts, aqi, prob, tr in rows
    ]
    return {"timing_stats": stats, "predictions": formatted_rows, "disclaimer": DISCLAIMER}

