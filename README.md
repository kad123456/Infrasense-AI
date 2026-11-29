# InfraWatch AI

InfraWatch AI is a Streamlit prototype for infrastructure project monitoring. It brings together project risk screening, portfolio analysis, scenario exploration, and delay/cost-overrun analysis in one dashboard.

> **Demo notice:** the default portfolio and training data are illustrative samples, not official or live project status. The risk classifier learns from generated sample data. Use the app to demonstrate the workflow, not to make real funding or delivery decisions.

## What a reviewer can explore

1. **Dashboard:** see the portfolio risk mix, highest-priority projects, and the threshold signals to review.
2. **Project Registry:** filter projects and inspect each model prediction and high-risk probability.
3. **What-If Simulator:** change project assumptions and compare the prediction before and after.
4. **Outcome Analysis:** inspect summary statistics and correlations, then estimate delay and cost overrun for a scenario.
5. **Add New Project:** enter a proposed project and receive an initial risk screen with practical recommendations.

The app starts with 17 named illustrative portfolio records, so its main pages are populated on first load without needing an API key or network connection. The separate `project_data.csv` contains 20 sample outcome records.

## Run locally

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The local app opens at `http://localhost:8501`.

## Deploy for an interview

The simplest option is Streamlit Community Cloud:

1. Create an empty GitHub repository (for example, `InfraWatch-AI`) and push this folder from PowerShell:

   ```powershell
   git init
   git add .
   git commit -m "Prepare InfraWatch AI demo"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/InfraWatch-AI.git
   git push -u origin main
   ```

   Keep `app.py`, `requirements.txt`, `project_data.csv`, and the `.streamlit` folder at the repository root.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and choose **Create app**.
3. Select the repository and branch, set the main file to `app.py`, and deploy.
4. Open the generated `streamlit.app` link in a private browser window and use that URL on your resume or portfolio.

Community Cloud installs Python dependencies from `requirements.txt`. The included `.gitignore` excludes virtual environments and local Streamlit secrets. Do not commit API keys or `.streamlit/secrets.toml`.

## CSV formats

### Outcome analysis

Upload a CSV containing numeric columns `budget`, `timeline`, `team_size`, `contractor_score`, `complexity`, `location_risk`, `delay`, and `cost_overrun`. A `project_name` column is optional. Values are shown in the units present in the file; the bundled sample does not define units.

### Risk scoring

The risk-project uploader expects `project_name`, `project_type`, `state`, `ministry`, `sanctioned_budget_cr`, `budget_utilised_pct`, `planned_duration_mo`, `elapsed_pct`, `land_acquisition_pct`, `env_clearance_pct`, `contractor_rating`, `num_past_delays`, `timeline_buffer_mo`, `funding_released_pct`, and `revision_count`. The app provides a downloadable template.

## Model and data notes

- The dashboard risk classifier is a Gradient Boosting model trained on 1,000 generated records using domain-inspired labels. The displayed holdout accuracy is measured against that generated sample, not independent real-world outcomes.
- “High-risk probability” is the classifier's probability for its High class. It is not a calibrated probability of project failure.
- The outcome scenario models are Random Forest regressors fitted to the selected outcome CSV. The bundled sample has only 20 records, so estimates are exploratory and may not generalize.
- Correlation indicates association in the selected data; it does not establish causation.
- Optional government connector refreshes can be attempted from **Data Sources**. The app remains usable with the built-in demo portfolio if those endpoints are unavailable.

## Model training utility

`train_model.py` trains the delay and cost-overrun regressors from `project_data.csv` and writes `delay_model.pkl` and `cost_model.pkl`. The Streamlit analysis page trains from the currently selected dataset so uploaded records are included in its scenario estimates.
