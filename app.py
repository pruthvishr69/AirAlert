import os
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from loader import load_wide_hourly
from prepare import build_table, clean, add_features, feature_names, training_rows, load_weather
from train import time_split, train_model
from replay import pick_window, replay
from decide import ADVICE, DISCLAIMER

app = FastAPI(title="AirAlert AQI Spike Early Warning")

@app.on_event("startup")
def startup_event():
    aqi_path = os.getenv("AQI_CSV", "hebbal.csv")
    weather_path = os.getenv("WEATHER_CSV", "weather.csv")
    
    raw = load_wide_hourly(aqi_path)
    weather = load_weather(weather_path) if os.path.exists(weather_path) else None
    table = clean(build_table(raw, weather))
    d = add_features(table)
    
    app.state.features = feature_names(d)
    rows = training_rows(d)
    train, test, _ = time_split(rows)
    app.state.model = train_model(train, app.state.features)
    app.state.test = test

@app.get("/replay")
def run_live_replay():
    window = pick_window(app.state.test)
    rows, stats = replay(app.state.model, window, app.state.features, verbose=False)
    
    formatted_rows = [
        {
            "timestamp": str(ts),
            "aqi": round(aqi, 1),
            "spike_prob": round(prob, 3),
            "tier": tr,
            "advice": ADVICE[tr]
        }
        for ts, aqi, prob, tr in rows
    ]
    return {"timing_stats": stats, "predictions": formatted_rows, "disclaimer": DISCLAIMER}

@app.get("/", response_class=HTMLResponse)
def dashboard():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AirAlert — AQI Spike Early Warning</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }
    .container { max-width: 1000px; margin: 0 auto; }
    h1 { margin: 0 0 8px; font-size: 1.8rem; }
    .sub { color: #94a3b8; margin-bottom: 24px; font-size: 0.95rem; }
    .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }
    .card .label { color: #94a3b8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .card .val { font-size: 1.5rem; font-weight: 700; margin-top: 4px; }
    .banner { padding: 18px; border-radius: 10px; margin-bottom: 24px; border-left: 6px solid; background: #1e293b; }
    .banner.Alert { border-color: #ef4444; background: rgba(239, 68, 68, 0.12); }
    .banner.Watch { border-color: #f59e0b; background: rgba(245, 158, 11, 0.12); }
    .banner.Low { border-color: #10b981; background: rgba(16, 185, 129, 0.12); }
    .advice-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; margin-top: 12px; }
    .advice-item { background: rgba(15, 23, 42, 0.6); padding: 10px 12px; border-radius: 8px; font-size: 0.9rem; }
    .advice-item strong { display: block; color: #e2e8f0; margin-bottom: 4px; }
    table { width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; }
    th, td { padding: 12px 16px; text-align: left; border-bottom: 1px solid #334155; font-size: 0.92rem; }
    th { background: #0f172a; color: #94a3b8; font-weight: 600; }
    .badge { padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; display: inline-block; }
    .badge.Alert { background: #ef4444; color: #fff; }
    .badge.Watch { background: #f59e0b; color: #0f172a; }
    .badge.Low { background: #10b981; color: #0f172a; }
    .disclaimer { margin-top: 20px; font-size: 0.82rem; color: #64748b; text-align: center; }
  </style>
</head>
<body>
  <div class="container">
    <h1>AirAlert — AQI Spike Early Warning</h1>
    <div class="sub">Live 48-hour test stream replay &bull; 2-hour advance spike onset forecast</div>

    <div id="banner" class="banner Low">Loading live forecast...</div>

    <div class="stats" id="stats"></div>

    <table>
      <thead>
        <tr>
          <th>Timestamp</th>
          <th>Current AQI</th>
          <th>2h Spike Prob</th>
          <th>Status Tier</th>
          <th>Primary Guidance</th>
        </tr>
      </thead>
      <tbody id="rows"></tbody>
    </table>

    <div class="disclaimer" id="disclaimer"></div>
  </div>

  <script>
    async function loadDashboard() {
      const res = await fetch('/replay');
      const data = await res.json();
      const preds = data.predictions;
      const stats = data.timing_stats;

      // Highlight highest severity tier in the replay window
      const top = preds.find(p => p.tier === 'Alert') || preds.find(p => p.tier === 'Watch') || preds[0];
      const banner = document.getElementById('banner');
      banner.className = 'banner ' + top.tier;
      let adviceHtml = '<div class="advice-grid">';
      for (const [group, text] of Object.entries(top.advice)) {
        adviceHtml += `<div class="advice-item"><strong>${group}</strong>${text}</div>`;
      }
      adviceHtml += '</div>';
      banner.innerHTML = `<strong>Peak Window Status: ${top.tier.toUpperCase()}</strong> (Timestamp: ${top.timestamp} &bull; AQI: ${top.aqi} &bull; Spike Prob: ${(top.spike_prob * 100).toFixed(1)}%)${adviceHtml}`;

      // Render model latency stats
      document.getElementById('stats').innerHTML = `
        <div class="card"><div class="label">Events Replayed</div><div class="val">${stats.events} hrs</div></div>
        <div class="card"><div class="label">Avg Inference</div><div class="val">${stats.avg_ms_per_event} ms</div></div>
        <div class="card"><div class="label">P95 Latency</div><div class="val">${stats.p95_ms} ms</div></div>
        <div class="card"><div class="label">Throughput</div><div class="val">${stats.batch_events_per_sec.toLocaleString()}/s</div></div>
      `;

      // Render hourly table
      const tbody = document.getElementById('rows');
      tbody.innerHTML = preds.map(p => {
        const mainAdvice = p.advice['Schools'] || p.advice['Everyone'] || '';
        return `<tr>
          <td>${p.timestamp}</td>
          <td><strong>${p.aqi}</strong></td>
          <td>${(p.spike_prob * 100).toFixed(1)}%</td>
          <td><span class="badge ${p.tier}">${p.tier}</span></td>
          <td>${mainAdvice}</td>
        </tr>`;
      }).join('');

      document.getElementById('disclaimer').textContent = data.disclaimer;
    }
    loadDashboard();
  </script>
</body>
</html>"""

