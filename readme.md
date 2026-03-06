# 📊 CampaignPulse — Campaign Performance Predictor

A full-stack analytics application that uses machine learning to predict lead volume from campaign inputs, identify budget diminishing returns, and recommend optimised budget distribution across platforms.

---

## 🏗️ Tech Stack

| Layer    | Technology                                    |
|----------|-----------------------------------------------|
| Backend  | Python · Flask · scikit-learn · pandas · NumPy |
| Frontend | HTML5 · Inline CSS · Vanilla JS · Chart.js     |
| Model    | Gradient Boosting Regressor (GBR)              |

---

## 🚀 Quick Start

### 1. Clone / unzip the project

```bash
cd campaign-predictor
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Flask backend

```bash
python app.py
```

The API starts at **http://localhost:5000**

### 5. Open the frontend

Open `index.html` directly in your browser. No build step required.

> **CORS note**: The frontend calls `http://localhost:5000`. Ensure the Flask server is running before opening the UI.

---

## 📐 Application Features

### 01 · Overview
- KPI cards: total training records, model R², MAE
- Avg Leads & CPL per platform (bar charts)
- Gradient Boosting feature importance visualisation
- Spend vs Leads scatter plot (all platforms)
- Platform summary table with efficiency rating

### 02 · Predict Leads
- Input: platform + ad spend → predicted leads, conversions, CPL, leads-per-$1k
- Multi-platform spend vs leads curve (all 5 platforms overlaid)

### 03 · Diminishing Returns
- Per-platform spend curve with annotated threshold line
- Marginal leads per $1,000 incremental spend chart
- Threshold = point where marginal return drops below 20% of initial rate

### 04 · Budget Optimizer
- Input total budget → optimised split across platforms
- Allocation anchored to each platform's diminishing-returns threshold
- Donut chart + bar chart + allocation table with OPTIMAL / OVER THRESH status

### 05 · Forecast Table
- User-defined budget scenarios (comma-separated)
- Total leads, conversions, CPL, cost-per-conversion per scenario
- Lead lift % between successive scenarios

---

## 🤖 Model Details

| Attribute         | Value                       |
|-------------------|-----------------------------|
| Algorithm         | Gradient Boosting Regressor |
| Target            | Lead Volume                 |
| Features          | platform (encoded), ad_spend, impressions, clicks, CTR, CPM |
| Hyperparameters   | n_estimators=200, max_depth=5, lr=0.08 |
| Train/Test Split  | 80 / 20                     |
| Synthetic Records | 600                         |

### Synthetic Data Generation
Data is generated at startup with realistic platform-specific parameters:

| Platform   | Avg CPC | Avg CTR | Avg CVR | Avg CPL |
|------------|---------|---------|---------|---------|
| Google Ads | $2.80   | 4.5%    | 14%     | $18     |
| Meta       | $1.40   | 3.8%    | 11%     | $12     |
| LinkedIn   | $6.50   | 1.8%    | 20%     | $42     |
| TikTok     | $0.90   | 6.2%    | 7%      | $9      |
| YouTube    | $3.20   | 2.5%    | 9%      | $22     |

A **log-diminishing function** is applied to impressions and leads to simulate realistic budget saturation.

---

## 🔌 API Endpoints

| Method | Endpoint                    | Description                              |
|--------|-----------------------------|------------------------------------------|
| GET    | `/api/overview`             | KPIs, platform summary, feature importance |
| GET    | `/api/scatter-data`         | 200-sample scatter data                  |
| POST   | `/api/predict`              | Predict leads for platform + spend       |
| GET    | `/api/diminishing-returns`  | DR curve & threshold for a platform      |
| POST   | `/api/optimize`             | Optimise budget across platforms         |
| POST   | `/api/forecast`             | Multi-scenario forecast table            |

### Sample Request — Predict

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"platform": "Google Ads", "ad_spend": 8000}'
```

### Sample Request — Optimize

```bash
curl -X POST http://localhost:5000/api/optimize \
  -H "Content-Type: application/json" \
  -d '{"budget": 75000}'
```

### Sample Request — Forecast

```bash
curl -X POST http://localhost:5000/api/forecast \
  -H "Content-Type: application/json" \
  -d '{"budgets": [10000, 25000, 50000, 100000]}'
```

---

## 📁 File Structure

```
campaign-predictor/
├── app.py            # Flask backend + ML model + data generation
├── index.html        # Single-file frontend (HTML + CSS + JS)
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

---

## 🔧 Customisation

To swap in real data, replace the `generate_data()` function in `app.py` with a CSV loader:

```python
import pandas as pd
df = pd.read_csv('your_campaign_data.csv')
```

Ensure columns: `platform`, `ad_spend`, `impressions`, `clicks`, `ctr`, `cpm`, `leads`, `conversions`.

---

## 📄 Licence

MIT — free to use and modify.