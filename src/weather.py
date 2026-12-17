import requests
from typing import Dict, Any, List


def fetch_fungal_weather_forecast(lat: float = 16.7050, lon: float = 74.2433) -> Dict[str, Any]:
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}"
        f"&daily=temperature_2m_max,temperature_2m_min,relative_humidity_2m_mean,precipitation_sum"
        f"&timezone=auto"
    )
    try:
        res = requests.get(url, timeout=4)
        res.raise_for_status()
        daily = res.json()["daily"]
        source = "Live Open-Meteo API"
    except Exception:
        # Offline fallback so demos never break without internet
        daily = {
            "time": ["Day 1", "Day 2", "Day 3", "Day 4", "Day 5", "Day 6", "Day 7"],
            "temperature_2m_max": [27.5, 26.8, 25.4, 24.9, 25.2, 26.5, 27.9],
            "temperature_2m_min": [18.2, 18.8, 19.1, 18.5, 17.9, 18.0, 18.4],
            "relative_humidity_2m_mean": [72, 78, 84, 86, 79, 71, 66],
            "precipitation_sum": [0.0, 1.5, 6.2, 4.8, 1.0, 0.0, 0.0],
        }
        source = "Offline Weather Fallback"

    forecast_rows: List[Dict[str, Any]] = []
    for i in range(len(daily["time"])):
        t_max = daily["temperature_2m_max"][i]
        t_min = daily["temperature_2m_min"][i]
        t_avg = (t_max + t_min) / 2.0
        rh = daily["relative_humidity_2m_mean"][i]
        rain = daily["precipitation_sum"][i]

        # Fungal blight thrives in 18–26°C with high humidity & leaf wetness
        risk = 20
        if 18 <= t_avg <= 26:
            risk += 30
        if rh >= 75:
            risk += 35
        elif rh >= 65:
            risk += 15
        if rain > 1.0:
            risk += 15
        risk = min(risk, 100)

        level = "High" if risk >= 75 else ("Moderate" if risk >= 50 else "Low")
        forecast_rows.append({
            "Date": daily["time"][i],
            "Temp (°C)": f"{t_min:.1f}–{t_max:.1f}",
            "Humidity (%)": int(rh),
            "Rain (mm)": round(float(rain), 1),
            "Fungal Risk Score": risk,
            "Alert Level": level,
        })

    return {"source": source, "days": forecast_rows}
