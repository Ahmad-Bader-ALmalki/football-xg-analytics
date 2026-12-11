# Football xG Analytics

An extension of the AI Prediction Lab bootcamp notebooks, using a logistic regression model to estimate the probability that a football shot becomes a goal. This draft separates model code, visualization code, and dashboard UI.

## Features
- Tournament and team filters, summary metrics, interactive shot map
- Player and team comparisons using StatsBomb xG
- Interactive pre-shot probability estimator
- Held-out ROC AUC, Brier score, log loss and ROC curves

## Run locally
Use Python 3.10–3.12. Place your authorized `shots.csv` in `data/`. This project loads the existing local CSV; it does not download or regenerate the dataset. In the project directory:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell (instead): .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Data and attribution

**Data source:** [StatsBomb Open Data](https://github.com/hudl/open-data). The CSV was prepared for the AI Prediction Lab bootcamp from StatsBomb data. Credit is due to StatsBomb and the bootcamp for the dataset and starter notebooks. This repository does not claim ownership of the underlying data or grant rights to redistribute it.

- Dataset path: `data/shots.csv`. No automatic data download is performed.
- Review the [StatsBomb data terms](https://github.com/hudl/open-data/blob/master/LICENSE.pdf) and any applicable bootcamp terms before sharing the CSV or publishing an interactive dashboard. Attribution is not a substitute for authorization.
- The dashboard displays the data-source link and references the StatsBomb logo from [Hudl's official public image repository](https://github.com/hudl/public-images). For offline use or reliable deployment, obtain the official dark-background SVG from that repository and save it as `assets/statsbomb.svg`; the dashboard will use the local image if present. The legacy [Media Pack](https://statsbomb.com/media-pack/) may redirect.
- The CSV remains ignored by Git until redistribution permission is confirmed. For hosting, provide the authorized file at the same path using a permitted method. Do not publish course notebooks without permission.

## Model methodology
The probability model reproduces the Day 3 configuration (C=10, unweighted logistic regression, original feature engineering). The model evaluation uses a stratified shot-level 80/20 split with seed 42. The new-shot model is separately fitted on the full dataset. No outcome, shot endpoint or StatsBomb xG is used as a predictor. Player and team analytics use StatsBomb xG rather than in-sample predictions.

## Limitations
Coordinates are in StatsBomb units, not meters. The shot-level split does not guarantee separation by match. Predictions for unusual feature combinations are uncertain. This is an educational project, not a production scouting tool. The original model and educational notebooks belong to their respective authors; this dashboard is an extension, not a claim of independent development of all components.

## Version 2
- Switch between English and Arabic via the sidebar. Player names remain as recorded in the source data; some Streamlit controls retain browser/library styling.
- Redesigned header, wider sidebar, single tournament selector, larger shot map, attacking-half view, density map and outcome filter (map only).
- Sort player/team comparisons by goals, xG, goals minus xG, conversion or shots.
- Explainable AI: exact additive logistic-regression feature contributions relative to mean transformed training features. These are log-odds differences, not causal effects or probability percentage changes. The original model training configuration is unchanged.

## Version 3
- Descriptive project title and a simpler bilingual interface.
- Shorter labels and captions; technical evaluation and limitations remain available.
- Model, dataset, chart code and dependencies are unchanged.

## Version 4
- Minimal bilingual interface, concise chart labels, and optional model information and technical details.
- Data attribution remains visible; methodology, course attribution, publication requirements and limitations remain documented here.
- Model, dataset, charts and dependencies unchanged.

## Version 5
- Click a shot in the overview or player map to reveal player, team, minute, goal/no goal, StatsBomb xG, shot type and tournament below the pitch. No numeric xG hover tooltip.
- Shot markers range from 7 to 18 px with improved opacity; xG still determines marker size. Half-pitch axes preserve pitch proportions and crop to the attacking half.
- Density mode remains aggregate-only. Model and dataset unchanged.
