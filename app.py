from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────
# 1. SYNTHETIC DATA GENERATION
# ─────────────────────────────────────────────
np.random.seed(42)
N = 600

PLATFORMS = ['Google Ads', 'Meta', 'LinkedIn', 'TikTok', 'YouTube']
PLATFORM_PARAMS = {
    'Google Ads': {'cpc': 2.8,  'ctr': 0.045, 'cvr': 0.14, 'cpl': 18},
    'Meta':       {'cpc': 1.4,  'ctr': 0.038, 'cvr': 0.11, 'cpl': 12},
    'LinkedIn':   {'cpc': 6.5,  'ctr': 0.018, 'cvr': 0.20, 'cpl': 42},
    'TikTok':     {'cpc': 0.9,  'ctr': 0.062, 'cvr': 0.07, 'cpl': 9},
    'YouTube':    {'cpc': 3.2,  'ctr': 0.025, 'cvr': 0.09, 'cpl': 22},
}

def generate_data():
    rows = []
    for _ in range(N):
        platform = np.random.choice(PLATFORMS)
        p = PLATFORM_PARAMS[platform]
        spend = np.random.uniform(500, 25000)
        impressions = int((spend / p['cpc']) * np.random.uniform(0.85, 1.15) * 1000
                          / (1 + 0.00002 * spend))
        ctr_noise = p['ctr'] * np.random.uniform(0.7, 1.3)
        clicks = int(impressions * ctr_noise)
        cpm = (spend / impressions) * 1000 if impressions else 0
        base_leads = (spend / p['cpl']) * (1 - np.exp(-spend / 8000))
        leads = max(0, int(base_leads * np.random.uniform(0.75, 1.25)))
        conversions = int(leads * p['cvr'] * np.random.uniform(0.6, 1.4))
        rows.append({
            'platform': platform,
            'ad_spend': round(spend, 2),
            'impressions': impressions,
            'clicks': clicks,
            'ctr': round(ctr_noise * 100, 3),
            'cpm': round(cpm, 2),
            'leads': leads,
            'conversions': conversions,
            'cost_per_lead': round(spend / leads, 2) if leads else None,
        })
    return pd.DataFrame(rows)

df = generate_data()

# ─────────────────────────────────────────────
# 2. MODEL TRAINING
# ─────────────────────────────────────────────
le = LabelEncoder()
df['platform_enc'] = le.fit_transform(df['platform'])

FEATURES = ['platform_enc', 'ad_spend', 'impressions', 'clicks', 'ctr', 'cpm']
X = df[FEATURES]
y = df['leads']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = GradientBoostingRegressor(n_estimators=200, max_depth=5,
                                   learning_rate=0.08, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
MODEL_R2  = round(r2_score(y_test, y_pred), 4)
MODEL_MAE = round(mean_absolute_error(y_test, y_pred), 2)

feature_importance = dict(zip(FEATURES, model.feature_importances_.round(4)))

# ─────────────────────────────────────────────
# 3. HELPER FUNCTIONS
# ─────────────────────────────────────────────
def _predict_leads(platform, spend):
    p   = PLATFORM_PARAMS[platform]
    enc = le.transform([platform])[0]
    imp = int((spend / p['cpc']) * 1000 / (1 + 0.00002 * spend))
    clk = int(imp * p['ctr'])
    cpm_v = (spend / imp) * 1000 if imp else 0
    X_in = pd.DataFrame([[enc, spend, imp, clk, p['ctr'] * 100, cpm_v]], columns=FEATURES)
    return float(model.predict(X_in)[0])

def compute_diminishing_returns(platform):
    spend_range = np.linspace(500, 30000, 60)
    results = []
    for spend in spend_range:
        leads = _predict_leads(platform, spend)
        results.append({'spend': round(float(spend), 0), 'leads': round(leads, 1)})
    marginals = []
    for i in range(1, len(results)):
        dl = results[i]['leads'] - results[i-1]['leads']
        ds = (results[i]['spend'] - results[i-1]['spend']) / 1000
        marginals.append(round(dl / ds, 4) if ds else 0)
    threshold_idx = next(
        (i for i, m in enumerate(marginals) if marginals[0] > 0 and m < marginals[0] * 0.2),
        len(marginals) - 1
    )
    return results, float(results[threshold_idx]['spend']), marginals

def optimize_budget(total_budget):
    thresholds = {}
    for plat in PLATFORMS:
        _, thresh, _ = compute_diminishing_returns(plat)
        thresholds[plat] = thresh
    raw_total = sum(thresholds.values())
    result = []
    for plat in PLATFORMS:
        spend = round(thresholds[plat] / raw_total * total_budget, 2)
        leads = _predict_leads(plat, spend)
        result.append({
            'platform': plat,
            'allocated_budget': spend,
            'pct_of_total': round(spend / total_budget * 100, 1),
            'predicted_leads': round(leads, 0),
            'diminishing_returns_threshold': round(thresholds[plat], 0),
        })
    return sorted(result, key=lambda x: x['predicted_leads'], reverse=True)

def generate_forecast(budgets):
    rows = []
    for budget in budgets:
        alloc = optimize_budget(budget)
        total_leads = sum(r['predicted_leads'] for r in alloc)
        total_conv  = sum(r['predicted_leads'] * PLATFORM_PARAMS[r['platform']]['cvr'] for r in alloc)
        rows.append({
            'budget': budget,
            'total_leads': round(total_leads, 0),
            'total_conversions': round(total_conv, 0),
            'cost_per_lead': round(budget / total_leads, 2) if total_leads else 0,
            'cost_per_conversion': round(budget / total_conv, 2) if total_conv else 0,
        })
    return rows

# ─────────────────────────────────────────────
# 4. FRONTEND ROUTE
# ─────────────────────────────────────────────
@app.route('/')
def serve_frontend():
    return send_from_directory('.', 'index.html')

# ─────────────────────────────────────────────
# 5. API ROUTES
# ─────────────────────────────────────────────
@app.route('/api/overview')
def overview():
    return jsonify({
        'total_records': len(df),
        'model_r2': MODEL_R2,
        'model_mae': MODEL_MAE,
        'feature_importance': feature_importance,
        'platforms': PLATFORMS,
        'summary': {
            plat: {
                'avg_spend':   round(df[df.platform == plat]['ad_spend'].mean(), 2),
                'avg_leads':   round(df[df.platform == plat]['leads'].mean(), 2),
                'avg_cpl':     round(df[df.platform == plat]['cost_per_lead'].mean(), 2),
                'total_leads': int(df[df.platform == plat]['leads'].sum()),
            }
            for plat in PLATFORMS
        }
    })

@app.route('/api/scatter-data')
def scatter_data():
    sample = df.sample(200, random_state=1)[
        ['platform', 'ad_spend', 'leads', 'impressions', 'clicks', 'cost_per_lead']
    ].dropna().to_dict(orient='records')
    return jsonify({'data': sample})

@app.route('/api/predict', methods=['POST'])
def predict():
    data     = request.get_json()
    platform = data.get('platform', 'Google Ads')
    spend    = float(data.get('ad_spend', 5000))
    if platform not in PLATFORMS:
        return jsonify({'error': 'Invalid platform'}), 400
    leads = _predict_leads(platform, spend)
    conv  = leads * PLATFORM_PARAMS[platform]['cvr']
    return jsonify({
        'platform': platform,
        'ad_spend': spend,
        'predicted_leads': round(leads, 1),
        'predicted_conversions': round(conv, 1),
        'estimated_cpl': round(spend / leads, 2) if leads else 0,
    })

@app.route('/api/diminishing-returns')
def diminishing_returns():
    platform = request.args.get('platform', 'Google Ads')
    if platform not in PLATFORMS:
        return jsonify({'error': 'Invalid platform'}), 400
    curve, threshold, marginals = compute_diminishing_returns(platform)
    return jsonify({'platform': platform, 'curve': curve,
                    'threshold': threshold, 'marginals': marginals})

@app.route('/api/optimize', methods=['POST'])
def optimize():
    data   = request.get_json()
    budget = float(data.get('budget', 50000))
    if budget <= 0:
        return jsonify({'error': 'Budget must be positive'}), 400
    return jsonify({'budget': budget, 'allocations': optimize_budget(budget)})

@app.route('/api/forecast', methods=['POST'])
def forecast():
    data    = request.get_json()
    budgets = [float(b) for b in data.get('budgets', [10000, 25000, 50000, 100000, 200000]) if float(b) > 0]
    return jsonify({'forecasts': generate_forecast(budgets)})

if __name__ == '__main__':
    print(f"Model trained — R²: {MODEL_R2}, MAE: {MODEL_MAE}")
    app.run(debug=True, port=5000)