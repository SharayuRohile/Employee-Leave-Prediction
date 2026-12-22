import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "knn.pkl")

# Human-readable UI options -> numeric values expected by knn.pkl
EDUCATION_MAP = {
    "Bachelors": 0,
    "Masters": 1,
    "PHD": 2,
}

CITY_MAP = {
    "Bangalore": 0,
    "Pune": 1,
    "New Delhi": 2,
}

GENDER_MAP = {
    "Male": 0,
    "Female": 1,
}

BENCHED_MAP = {
    "No": 0,
    "Yes": 1,
}

LABEL_NAMES = {
    0: "Stayed (Class 0)",
    1: "Left / Churned (Class 1)",
}

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>TalentPulse AI · KNN Classifier</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet" />
  <style>
    :root {
      --bg-0: #070b14;
      --bg-1: #0d1426;
      --card: rgba(17, 25, 46, 0.78);
      --card-strong: rgba(23, 34, 62, 0.92);
      --border: rgba(148, 163, 184, 0.16);
      --border-glow: rgba(56, 189, 248, 0.45);
      --text: #f8fafc;
      --muted: #94a3b8;
      --indigo: #6366f1;
      --cyan: #06b6d4;
      --emerald: #10b981;
      --amber: #f59e0b;
      --rose: #f43f5e;
    }

    * { box-sizing: border-box; }

    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Plus Jakarta Sans", ui-sans-serif, system-ui, sans-serif;
      color: var(--text);
      background:
        radial-gradient(900px 520px at 10% -5%, rgba(99, 102, 241, 0.28), transparent 60%),
        radial-gradient(760px 480px at 92% 4%, rgba(6, 182, 212, 0.22), transparent 58%),
        radial-gradient(640px 460px at 50% 105%, rgba(16, 185, 129, 0.14), transparent 60%),
        linear-gradient(180deg, var(--bg-0), var(--bg-1));
      padding: 36px 18px 56px;
    }

    .shell {
      max-width: 1040px;
      margin: 0 auto;
    }

    .topbar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      margin-bottom: 26px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 14px;
    }

    .logo {
      width: 46px;
      height: 46px;
      border-radius: 14px;
      display: grid;
      place-items: center;
      font-weight: 800;
      font-size: 1.15rem;
      background: linear-gradient(135deg, var(--indigo), var(--cyan));
      box-shadow: 0 12px 30px rgba(6, 182, 212, 0.28);
    }

    h1 {
      margin: 0;
      font-size: clamp(1.45rem, 2.5vw, 2rem);
      font-weight: 800;
      letter-spacing: -0.03em;
    }

    .subtitle {
      margin: 3px 0 0;
      color: var(--muted);
      font-size: 0.92rem;
    }

    .pills {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .pill {
      padding: 7px 13px;
      border-radius: 999px;
      background: var(--card-strong);
      border: 1px solid var(--border);
      color: #cbd5e1;
      font-size: 0.8rem;
      font-weight: 600;
      backdrop-filter: blur(12px);
    }

    .bento {
      display: grid;
      grid-template-columns: 1.45fr 0.95fr;
      gap: 22px;
      align-items: start;
    }

    @media (max-width: 880px) {
      .bento { grid-template-columns: 1fr; }
    }

    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 22px;
      padding: 26px;
      backdrop-filter: blur(16px);
      box-shadow: 0 24px 60px rgba(2, 6, 23, 0.48);
    }

    .panel-title {
      margin: 0 0 4px;
      font-size: 1.08rem;
      font-weight: 700;
    }

    .panel-desc {
      margin: 0 0 20px;
      color: var(--muted);
      font-size: 0.86rem;
    }

    .form-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }

    @media (max-width: 560px) {
      .form-grid { grid-template-columns: 1fr; }
    }

    .field label {
      display: block;
      font-size: 0.82rem;
      font-weight: 600;
      color: #e2e8f0;
      margin-bottom: 7px;
    }

    .field select,
    .field input {
      width: 100%;
      padding: 12px 14px;
      border-radius: 12px;
      border: 1px solid var(--border);
      background: var(--card-strong);
      color: var(--text);
      font-family: inherit;
      font-size: 0.92rem;
      outline: none;
      transition: border-color 0.16s ease, box-shadow 0.16s ease, transform 0.12s ease;
    }

    .field select:focus,
    .field input:focus {
      border-color: var(--border-glow);
      box-shadow: 0 0 0 4px rgba(6, 182, 212, 0.15);
    }

    .actions {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-top: 22px;
    }

    .btn {
      border: 0;
      border-radius: 13px;
      padding: 13px 22px;
      font-family: inherit;
      font-size: 0.92rem;
      font-weight: 700;
      cursor: pointer;
      transition: transform 0.12s ease, filter 0.16s ease, box-shadow 0.16s ease;
    }

    .btn:hover { transform: translateY(-1px); }
    .btn:active { transform: translateY(0); }

    .btn-primary {
      flex: 1;
      min-width: 180px;
      color: #ffffff;
      background: linear-gradient(135deg, var(--indigo), var(--cyan));
      box-shadow: 0 12px 28px rgba(79, 70, 229, 0.35);
    }

    .btn-ghost {
      color: #e2e8f0;
      background: var(--card-strong);
      border: 1px solid var(--border);
    }

    .insight-card {
      border-radius: 18px;
      padding: 22px;
      border: 1px solid rgba(16, 185, 129, 0.35);
      background: linear-gradient(155deg, rgba(16, 185, 129, 0.15), rgba(6, 182, 212, 0.08));
    }

    .insight-card.alert {
      border-color: rgba(245, 158, 11, 0.42);
      background: linear-gradient(155deg, rgba(245, 158, 11, 0.16), rgba(244, 63, 94, 0.08));
    }

    .insight-card.error {
      border-color: rgba(244, 63, 94, 0.48);
      background: rgba(244, 63, 94, 0.14);
    }

    .status-tag {
      display: inline-flex;
      align-items: center;
      gap: 7px;
      font-size: 0.76rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: #6ee7b7;
    }

    .alert .status-tag { color: #fcd34d; }
    .error .status-tag { color: #fda4af; }

    .prediction-headline {
      margin: 10px 0 6px;
      font-size: 1.55rem;
      font-weight: 800;
      letter-spacing: -0.02em;
    }

    .prediction-sub {
      margin: 0 0 18px;
      color: #cbd5e1;
      font-size: 0.88rem;
      line-height: 1.5;
    }

    .bar-group { margin-bottom: 14px; }

    .bar-meta {
      display: flex;
      justify-content: space-between;
      font-size: 0.84rem;
      font-weight: 600;
      margin-bottom: 6px;
    }

    .bar-track {
      height: 10px;
      border-radius: 999px;
      background: rgba(15, 23, 42, 0.72);
      overflow: hidden;
      border: 1px solid var(--border);
    }

    .bar-fill {
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, var(--indigo), var(--cyan));
      transition: width 0.45s cubic-bezier(0.22, 1, 0.36, 1);
    }

    .summary-list {
      margin-top: 18px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }

    .kv {
      background: rgba(15, 23, 42, 0.55);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 10px 12px;
    }

    .kv span {
      display: block;
      font-size: 0.72rem;
      color: var(--muted);
    }

    .kv strong {
      font-size: 0.86rem;
      color: #f8fafc;
    }

    .empty-state {
      text-align: center;
      padding: 36px 14px;
      color: var(--muted);
    }

    .empty-state p { margin: 8px 0 0; font-size: 0.9rem; line-height: 1.55; }
  </style>
</head>
<body>
  <div class="shell">
    <header class="topbar">
      <div class="brand">
        <div class="logo">K</div>
        <div>
          <h1>TalentPulse KNN Studio</h1>
          <p class="subtitle">Human-readable employee inference UI powered by Flask &amp; Render</p>
        </div>
      </div>
      <div class="pills">
        <span class="pill">k = {{ n_neighbors }}</span>
        <span class="pill">Metric: {{ metric }}</span>
        <span class="pill">8 Features</span>
      </div>
    </header>

    <main class="bento">
      <section class="panel">
        <h2 class="panel-title">Employee Profile</h2>
        <p class="panel-desc">Select readable categories and numeric metrics—encoding happens automatically on the server.</p>

        <form method="POST" action="/predict">
          <div class="form-grid">
            <div class="field">
              <label for="education">Education Level</label>
              <select id="education" name="education" required>
                {% for label in education_options %}
                  <option value="{{ label }}" {% if values.get('education') == label %}selected{% endif %}>{{ label }}</option>
                {% endfor %}
              </select>
            </div>

            <div class="field">
              <label for="joining_year">Joining Year</label>
              <input id="joining_year" name="joining_year" type="number" min="1990" max="2035"
                     value="{{ values.get('joining_year', '2017') }}" required />
            </div>

            <div class="field">
              <label for="city">Office City</label>
              <select id="city" name="city" required>
                {% for label in city_options %}
                  <option value="{{ label }}" {% if values.get('city') == label %}selected{% endif %}>{{ label }}</option>
                {% endfor %}
              </select>
            </div>

            <div class="field">
              <label for="payment_tier">Payment Tier</label>
              <select id="payment_tier" name="payment_tier" required>
                {% for tier in ['1', '2', '3'] %}
                  <option value="{{ tier }}" {% if values.get('payment_tier', '3') == tier %}selected{% endif %}>Tier {{ tier }}</option>
                {% endfor %}
              </select>
            </div>

            <div class="field">
              <label for="age">Age (Years)</label>
              <input id="age" name="age" type="number" min="18" max="75"
                     value="{{ values.get('age', '28') }}" required />
            </div>

            <div class="field">
              <label for="gender">Gender</label>
              <select id="gender" name="gender" required>
                {% for label in gender_options %}
                  <option value="{{ label }}" {% if values.get('gender') == label %}selected{% endif %}>{{ label }}</option>
                {% endfor %}
              </select>
            </div>

            <div class="field">
              <label for="ever_benched">Ever Benched?</label>
              <select id="ever_benched" name="ever_benched" required>
                {% for label in benched_options %}
                  <option value="{{ label }}" {% if values.get('ever_benched') == label %}selected{% endif %}>{{ label }}</option>
                {% endfor %}
              </select>
            </div>

            <div class="field">
              <label for="experience">Experience in Current Domain (Years)</label>
              <input id="experience" name="experience" type="number" min="0" max="40"
                     value="{{ values.get('experience', '3') }}" required />
            </div>
          </div>

          <div class="actions">
            <button type="submit" class="btn btn-primary">Predict Outcome</button>
            <button type="button" class="btn btn-ghost" onclick="randomizeProfile()">Randomize</button>
          </div>
        </form>
      </section>

      <aside class="panel">
        <h2 class="panel-title">Prediction Output</h2>
        <p class="panel-desc">Nearest-neighbor confidence and readable profile summary.</p>

        {% if error %}
          <div class="insight-card error">
            <div class="status-tag">Input Error</div>
            <div class="prediction-headline">Could not score</div>
            <p class="prediction-sub">{{ error }}</p>
          </div>
        {% elif result %}
          <div class="insight-card {% if result.pred_class == 1 %}alert{% endif %}">
            <div class="status-tag">KNN Inference Complete</div>
            <div class="prediction-headline">{{ result.label }}</div>
            <p class="prediction-sub">
              Highest neighbor agreement: <strong>{{ result.confidence }}%</strong>
            </p>

            {% for item in result.probabilities %}
              <div class="bar-group">
                <div class="bar-meta">
                  <span>{{ item.label }}</span>
                  <span>{{ item.pct }}%</span>
                </div>
                <div class="bar-track">
                  <div class="bar-fill" style="width: {{ item.pct }}%;"></div>
                </div>
              </div>
            {% endfor %}
          </div>

          <div class="summary-list">
            <div class="kv"><span>Education</span><strong>{{ values.get('education') }}</strong></div>
            <div class="kv"><span>City</span><strong>{{ values.get('city') }}</strong></div>
            <div class="kv"><span>Gender</span><strong>{{ values.get('gender') }}</strong></div>
            <div class="kv"><span>Ever Benched</span><strong>{{ values.get('ever_benched') }}</strong></div>
          </div>
        {% else %}
          <div class="empty-state">
            <strong>Ready for your first prediction</strong>
            <p>Choose an employee profile on the left and click <strong>Predict Outcome</strong> to inspect class probabilities.</p>
          </div>
        {% endif %}
      </aside>
    </main>
  </div>

  <script>
    function randomizeProfile() {
      const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];
      document.getElementById("education").value = pick(["Bachelors", "Masters", "PHD"]);
      document.getElementById("joining_year").value = pick(["2015", "2016", "2017", "2018"]);
      document.getElementById("city").value = pick(["Bangalore", "Pune", "New Delhi"]);
      document.getElementById("payment_tier").value = pick(["1", "2", "3"]);
      document.getElementById("age").value = String(Math.floor(Math.random() * 17) + 23);
      document.getElementById("gender").value = pick(["Male", "Female"]);
      document.getElementById("ever_benched").value = pick(["No", "Yes"]);
      document.getElementById("experience").value = String(Math.floor(Math.random() * 6));
    }
  </script>
</body>
</html>
"""


def build_features_df(payload: dict) -> pd.DataFrame:
    education_label = payload["education"]
    city_label = payload["city"]
    gender_label = payload["gender"]
    benched_label = payload["ever_benched"]

    if education_label not in EDUCATION_MAP:
        raise ValueError(f"Unsupported Education option: {education_label}")
    if city_label not in CITY_MAP:
        raise ValueError(f"Unsupported City option: {city_label}")
    if gender_label not in GENDER_MAP:
        raise ValueError(f"Unsupported Gender option: {gender_label}")
    if benched_label not in BENCHED_MAP:
        raise ValueError(f"Unsupported Ever Benched option: {benched_label}")

    row = {
        "Education": EDUCATION_MAP[education_label],
        "JoiningYear": int(payload["joining_year"]),
        "City": CITY_MAP[city_label],
        "PaymentTier": int(payload["payment_tier"]),
        "Age": int(payload["age"]),
        "Gender": GENDER_MAP[gender_label],
        "EverBenched": BENCHED_MAP[benched_label],
        "ExperienceInCurrentDomain": int(payload["experience"]),
    }
    return pd.DataFrame([row])


def score_profile(payload: dict) -> dict:
    df = build_features_df(payload)
    pred_class = int(model.predict(df)[0])
    proba_arr = model.predict_proba(df)[0]
    classes = getattr(model, "classes_", list(range(len(proba_arr))))

    probs = []
    for cls, prob in zip(classes, proba_arr):
        cls_int = int(cls)
        probs.append({
            "class": cls_int,
            "label": LABEL_NAMES.get(cls_int, f"Class {cls_int}"),
            "pct": round(float(prob) * 100, 2),
        })

    top_prob = max((p["pct"] for p in probs), default=0.0)
    return {
        "pred_class": pred_class,
        "label": LABEL_NAMES.get(pred_class, f"Class {pred_class}"),
        "confidence": top_prob,
        "probabilities": probs,
    }


def render_page(values=None, result=None, error=None, status_code=200):
    html = render_template_string(
        HTML_TEMPLATE,
        values=values or {},
        result=result,
        error=error,
        education_options=list(EDUCATION_MAP.keys()),
        city_options=list(CITY_MAP.keys()),
        gender_options=list(GENDER_MAP.keys()),
        benched_options=list(BENCHED_MAP.keys()),
        n_neighbors=getattr(model, "n_neighbors", 5),
        metric=getattr(model, "effective_metric_", getattr(model, "metric", "minkowski")),
    )
    return html, status_code


@app.get("/")
def index():
    return render_page()


@app.post("/predict")
def predict():
    values = {
        "education": request.form.get("education", ""),
        "joining_year": request.form.get("joining_year", ""),
        "city": request.form.get("city", ""),
        "payment_tier": request.form.get("payment_tier", ""),
        "age": request.form.get("age", ""),
        "gender": request.form.get("gender", ""),
        "ever_benched": request.form.get("ever_benched", ""),
        "experience": request.form.get("experience", ""),
    }
    try:
        result = score_profile(values)
        return render_page(values=values, result=result)
    except Exception as exc:
        return render_page(values=values, error=str(exc), status_code=400)


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(score_profile(payload))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)