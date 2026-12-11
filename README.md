# Football xG Analytics

An interactive football analytics dashboard for exploring shot locations, comparing player and team performance, and estimating expected goals (xG).

Built with Python and Streamlit, the project extends the AI Prediction Lab bootcamp's starter notebooks and logistic regression model with a bilingual dashboard, interactive visualizations, and a shot simulator.

<!-- Add the verified live demo URL here once public deployment is authorized and tested. -->

## Screenshots

### Dashboard overview

![Dashboard overview](screenshots/overview.png)

### Players & teams

![Player and team analysis](screenshots/players.png)

### Shot simulator

![Shot simulator](screenshots/shot-simulator.png)

### Arabic interface

![Arabic dashboard](screenshots/arabic.png)

## Features

- Tournament and team filters with summary statistics.
- Interactive shot maps with goal/no-goal markers, attacking-half view, and shot density.
- Clickable shots showing the player, team, minute, outcome, xG, shot type, and tournament.
- Player and team comparisons by goals, xG, conversion rate, and goals minus xG.
- Shot simulator with probability estimates and feature contributions.
- Model evaluation using ROC curves, ROC AUC, Brier score, and log loss.
- English and Arabic interface.

## Dataset overview

| Metric | Value |
| --- | ---: |
| Shots | 7,622 |
| Goals | 748 |
| Players | 1,521 |
| International tournaments | 6 |
| Conversion rate | 9.81% |
| Total StatsBomb xG | 775.09 |

The dataset covers the 2018 and 2022 FIFA World Cups, Euro 2020 and 2024, AFCON 2023, and Copa América 2024.

## Technologies

Python · Streamlit · Pandas · NumPy · Scikit-learn · Plotly

## Model performance

The logistic regression model estimates the probability of a shot becoming a goal using its location, angle, distance, and available pre-shot characteristics.

| Metric | Logistic regression | StatsBomb |
| --- | ---: | ---: |
| ROC AUC ↑ | 0.8032 | 0.8152 |
| Brier score ↓ | 0.0739 | 0.0704 |
| Log loss ↓ | 0.2614 | 0.2516 |

Results are calculated on the same held-out set of 1,525 shots using a stratified 80/20 shot-level split (random state 42). The model uses C=10 without class weighting. A separate model fitted on the full dataset powers the shot simulator. Shot outcomes, endpoints, and StatsBomb xG are excluded from the model inputs. Player and team summaries use the original StatsBomb xG values.

The simulator's feature contributions represent differences in log-odds relative to mean transformed training features, not causal effects or percentage-point changes in probability.

## Project structure

```text
football-xg-analytics/
├── app.py                 # Streamlit interface
├── model.py               # Training, prediction and evaluation
├── charts.py              # Visualizations and pitch maps
├── i18n.py                # English and Arabic translations
├── shot_selection.py      # Shot selection handling
├── data/
│   └── shots.csv          # Authorized local dataset
├── screenshots/           # Dashboard screenshots
├── assets/                # Attribution assets
├── .streamlit/            # Dashboard configuration
├── requirements.txt
├── README.md
└── CHANGELOG.md
```

## Run locally

Python 3.10–3.12 is recommended. An authorized copy of `shots.csv` is required at `data/shots.csv`. The application does not download the dataset automatically.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, use `.venv\Scripts\Activate.ps1` in PowerShell instead of `source .venv/bin/activate` (and `python` instead of `python3` if needed).

Open [localhost:8501](http://localhost:8501) in your browser.

## Data source and credits

- **Data:** [StatsBomb Open Data](https://github.com/hudl/open-data), prepared for the AI Prediction Lab bootcamp.
- **Model and starter notebooks:** AI Prediction Lab bootcamp. This project extends that foundation rather than claiming independent authorship of the original model or course materials.
- **Attribution:** The dashboard references the StatsBomb source and logo. For reliable logo display, save the official dark-background SVG from [Hudl's public image repository](https://github.com/hudl/public-images) as `assets/statsbomb.svg`.

The underlying data and course materials remain subject to their respective terms. Review the [StatsBomb data terms](https://github.com/hudl/open-data/blob/master/LICENSE.pdf) and applicable bootcamp permissions before distributing the CSV, sharing notebooks, or publishing a public interactive deployment. Attribution alone does not authorize redistribution.

## Limitations

- Pitch coordinates use StatsBomb units rather than meters.
- The shot-level evaluation split does not ensure separation by match.
- Predictions for unusual input combinations may be unreliable.
- This is a portfolio and educational analytics project, not a validated production scouting tool.

## Development history

See [CHANGELOG.md](CHANGELOG.md) for the dashboard's development history.
