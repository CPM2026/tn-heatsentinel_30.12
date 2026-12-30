# TN-HeatSentinel: AI-Enabled Heat-Related Illness (HRI) Early Warning & Surveillance Prototype

An open-source, hybrid Event-Based Surveillance (EBS) and Environmental-Health Early Warning prototype modeled on **NCDC Health Sentinel**, **WHO EIOS**, and **EPIWATCH**, tailored for **Heat-Related Illnesses (HRI)** under Tamil Nadu's **National Programme on Climate Change and Human Health (NPCCHH)**.

## Architecture Overview
1. **Weather & Hazard Layer (`src/ingest_weather.py`)**: Pulls live temperature, relative humidity, and wind speed from the open-source **Open-Meteo API** across all 38 districts of Tamil Nadu and computes **Heat Index** and **WBGT (Wet Bulb Globe Temperature)** proxies.
2. **Vernacular Media & EBS Scanner (`src/ingest_tamil_media.py` & `src/nlp_classifier.py`)**: Scrapes public Tamil and English news RSS feeds, applies a bilingual Tamil-English keyword & severity classifier, and maps incidents to Tamil Nadu districts.
3. **Baseline Vulnerability Layer (`data/static_vulnerability.csv`)**: Combines district coastal/interior climatology, elderly population exposure, and urban heat island factors.
4. **Composite Risk Engine (`src/risk_engine.py`)**: Fuses Physical Hazard (H), Media Signal (E), Vulnerability (V), and Multi-Day Persistence (A) into a 0-100 **Heat-Health Early Warning Index (HHEWI)**.
5. **Epidemiologist Dashboard (`app.py`)**: Interactive **Streamlit** web application displaying district-level risk levels, live verified media signals, and downloadable alert bulletins.

## Quick Start (Local)
```bash
pip install -r requirements.txt
python src/run_pipeline.py
streamlit run app.py
```

## GitHub Actions Automation
The included `.github/workflows/daily_ingest.yml` runs automatically every 6 hours to fetch fresh weather and Tamil news feeds, recalculate district HHEWI risk scores, and commit updated datasets (`data/live_alerts.csv` and `data/media_signals.csv`) directly to your repository.

---
*Disclaimer: This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.*
