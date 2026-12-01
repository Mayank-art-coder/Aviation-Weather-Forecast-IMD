<div align="center">

# ENDEAVOUR 1
## Six-Hour Aviation Weather Forecasting at VABB

**A METAR-based machine learning system for aviation weather forecasting and fog-risk detection**

`Python` · `PyTorch` · `XGBoost` · `Temporal Fusion Transformer` · `Random Forest` · `Apache Airflow` · `FastAPI` · `Streamlit` · `MLflow` · `Evidently AI`

</div>

---

## Overview

Aviation operations depend on reliable forecasts of temperature, wind, pressure and visibility. Sudden deterioration in visibility and fog can affect landing and take-off decisions, causing diversions and delays.

**ENDEAVOUR 1** explores a machine learning approach to six-hour aviation weather forecasting for **Chhatrapati Shivaji Maharaj International Airport, Mumbai (VABB)**. It uses historical and recent METAR surface observations to forecast multiple weather variables and generate a separate low-visibility/fog alert.

The project was developed in response to a problem statement from **Meteorological Watch Office (MWO), Mumbai, India Meteorological Department (IMD)**. The central constraint was to build the forecasting approach using METAR observations alone, without relying on Numerical Weather Prediction (NWP), satellite or radiosonde inputs.

The work covers data acquisition, parsing and quality checks, feature engineering, baseline modelling, sequence modelling, model comparison, selective ensembling, evaluation and a dashboard/API-based delivery pipeline.

> **Project status:** Research and working prototype. The report describes the proposed operational MLOps design; it should not be interpreted as a fully validated production system or an officially adopted IMD forecasting service.

## Problem Statement

Build a system that forecasts aviation-relevant weather conditions at VABB six hours ahead using METAR surface observations. The project focuses on:

- Forecasting seven continuous weather targets: temperature, wind speed, wind gust, station pressure, visibility, and the U/V wind components.
- Detecting the risk of visibility falling below **1,000 metres** within the forecast horizon.
- Evaluating models using a chronological holdout period to avoid future-data leakage.
- Providing forecasts in a format that can be reviewed through an API and dashboard.

Fog detection is treated as a separate classification problem because fog events are rare compared with normal-weather observations.

## System Workflow

The forecasting pipeline follows a progressive modelling strategy: establish simple baselines, compare more advanced models, and retain the best-performing model for each target.

```text
Historical METAR archive (VABB)
              |
       Data acquisition
        (Ogimet / Selenium)
              |
      Parsing and cleaning
              |
       Feature engineering
              |
     Chronological data split
              |
    +---------+----------+
    |         |          |
 Persistence XGBoost   Sequence models
 baseline   baseline   (LSTM / TFT)
    |         |          |
    +---------+----------+
              |
       Model evaluation
              |
       Selective ensemble
       /       |         \
     TFT    XGBoost    Random Forest
  continuous pressure    fog alert
  forecasts              classifier
       \       |         /
        Timestamp-aligned
             merge
              |
      Six-hour forecast
       + fog probability
              |
       FastAPI /predict
              |
       Streamlit dashboard
```

![System workflow](assets/system_workflow.png)

## Dataset and Preprocessing

### Data source

Historical METAR reports for VABB were collected from the Ogimet archive.

| Dataset property | Details |
|---|---|
| Station | VABB – Mumbai |
| Source | Ogimet METAR archive |
| Period | January 2014 – December 2024 |
| Raw observations | 185,535 |
| Clean observations | 184,099 |
| Retention after cleaning | 99.8% |
| Observation frequency | Approximately every 30 minutes |
| Final feature columns | 22 |
| Evaluation strategy | Chronological train/validation/test split |

### Data preparation

The raw METAR reports were decoded into structured weather observations. Parsing covered wind, visibility, temperature/dewpoint and pressure groups. Physical plausibility checks were applied to remove invalid readings.

Important data-quality decisions included:

- Treating `CAVOK` and `9999` visibility reports as 10,000 metres.
- Avoiding the use of zero to represent missing gust values.
- Handling variable wind direction carefully.
- Flagging long observation gaps rather than filling them with artificial values.
- Preventing sequence windows from crossing flagged gaps.

A significant source-data gap was identified in February 2014. It was retained as a flagged gap rather than silently interpolated.

### Feature engineering

Fourteen derived features were added to the parsed observations. These included:

- Cyclic encodings for wind direction, hour of day and month.
- U/V wind components.
- Pressure and temperature trends.
- Dewpoint depression and cooling-related features.
- Gust excess and seasonal indicators.
- A data-gap flag.

These features were designed to represent temporal patterns and meteorological relationships while using only information available at or before the forecast timestamp.

## Modelling Approach

Multiple model families were evaluated rather than assuming that one architecture would work best for every variable.

| Model | Role in the experiments |
|---|---|
| Persistence | Simple reference baseline |
| XGBoost | Tabular regression baseline and pressure specialist |
| LSTM | Sequence-modelling baseline |
| Temporal Fusion Transformer (TFT) | Primary multi-variable forecasting model |
| Random Forest + SMOTE | Dedicated imbalanced fog classifier |

### Selective ensemble

The final proposed ensemble combines the strongest component for each task:

- **Temporal Fusion Transformer:** Primary continuous forecasting model.
- **XGBoost:** Specialist model for station pressure.
- **Random Forest with SMOTE:** Dedicated fog/low-visibility classifier.

Model outputs are aligned using their **target timestamps** before merging. This avoids mismatching predictions generated for different forecast times.

![Selective ensemble architecture](assets/ensemble_architecture.png)

### Fog detection and class imbalance

Fog observations were highly underrepresented, with an approximate normal-to-fog ratio of **258:1**. A dedicated classifier was therefore developed rather than relying only on the classification head of a multi-task sequence model.

SMOTE was applied to the training data, and the operating threshold was adjusted to prioritise recall. This reflects the project's aviation-safety objective: missing a low-visibility event can be more consequential than generating an additional alert.

## Results

The following results are reported on the 2024 chronological holdout set. Continuous-variable figures are standalone model comparisons; the final timestamp-matched ensemble uses a slightly different matched evaluation window.

### Six-hour forecasting performance

| Variable | Best model | Test RMSE | Aviation target |
|---|---|---:|---:|
| Temperature | TFT | 1.058 °C | ±2.0 °C |
| Wind speed | TFT | 2.253 kt | ±3.0 kt |
| Wind gust* | TFT | 3.044 kt | ±5.0 kt |
| Station pressure (QNH) | XGBoost | 0.739 hPa | ±1.0 hPa |
| Visibility | TFT | 461.7 m | ±500 m |
| U-wind component | TFT | 2.966 kt | ±3.0 kt |
| V-wind component | TFT | 2.629 kt | ±3.0 kt |

\* **Wind-gust limitation:** The source dataset did not contain observed gust coverage. Gust evaluation used a synthetic proxy based on wind speed and must not be interpreted as validation against true observed gust values.

### Fog / low-visibility classification

At an operating threshold of 0.10, the dedicated Random Forest model achieved:

| Metric | Result |
|---|---:|
| Recall | **93.3%** |
| True fog events detected | 182 of 195 |
| False negatives | 13 |
| False positives | 1,751 |
| Precision | 2.0% |
| F1 score | 0.039 |

The threshold deliberately favours recall over precision. The resulting false-alarm volume is substantial and would need operational review and further refinement before any real-world use.

### Key findings

- The TFT achieved the best reported six-hour RMSE for most continuous targets.
- XGBoost performed better than the sequence models for station pressure.
- Increasing the TFT input history from 12 to 24 hours improved visibility RMSE by 7.3% in the reported experiment.
- A dedicated fog classifier performed better for rare-event recall than the embedded sequence-model classification head.
- Chronological evaluation and timestamp-based merging were essential to avoid misleading results.

## Validation Strategy

To reflect real forecasting conditions, the dataset was split by time rather than randomly shuffled:

| Split | Period | Purpose |
|---|---|---|
| Training | 2014–2021 | Model fitting |
| Validation | 2022–2023 | Model selection and tuning |
| Test | 2024 | Final holdout evaluation |

The 2024 test period was held back until final evaluation. This reduces the risk of future observations leaking into training and producing overly optimistic metrics.

Models were compared with persistence baselines. Regression performance was assessed using RMSE and skill relative to persistence, while fog classification was evaluated using precision, recall and F1 score.

## Inference and Dashboard

The project includes an inference and visualisation workflow intended to make model outputs easier to inspect.

- **FastAPI:** Provides a `/predict` endpoint for forecast requests.
- **Streamlit:** Presents the six-hour forecast, weather-variable trends and low-visibility alert information.
- **Forecast outputs:** Include continuous weather predictions and a fog probability/alert.
- **Visual monitoring:** The dashboard presents forecast summaries and trend charts for review.

![Forecast dashboard](assets/dashboard_overview.png)

![Fog alert panel](assets/fog_alert_panel.png)

![Forecast trends](assets/forecast_trends.png)

## Proposed MLOps Architecture

The report also outlines an operational workflow for recurring data refresh and model monitoring:

1. Apache Airflow schedules the METAR acquisition and preprocessing workflow.
2. New observations are validated and transformed using the same feature pipeline.
3. FastAPI serves model predictions.
4. Forecasts and prediction metadata are logged.
5. Evidently AI is proposed for monitoring data or prediction drift.
6. Sustained degradation can trigger an alert and a retraining/review workflow.
7. MLflow is proposed for model registry and champion–challenger management.

![Proposed MLOps pipeline](assets/mlops_pipeline.png)

This is the proposed operational architecture described in the project report; individual components should only be described as live if they are present and running in the repository.

## Technology Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Data acquisition | Selenium |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch |
| Forecasting architectures | LSTM, Temporal Fusion Transformer |
| Imbalanced classification | SMOTE, Random Forest |
| API | FastAPI |
| Dashboard | Streamlit |
| Workflow orchestration | Apache Airflow |
| Experiment tracking / registry | MLflow |
| Drift monitoring | Evidently AI |
| Visualisation | Plotly / dashboard charts |

## Repository Structure

The structure below is a suggested presentation for the GitHub repository. Adjust folder names to match the actual files committed.

```text
ENDEAVOUR-1/
├── README.md
├── assets/
│   ├── system_workflow.png
│   ├── ensemble_architecture.png
│   ├── dashboard_overview.png
│   ├── fog_alert_panel.png
│   ├── forecast_trends.png
│   └── mlops_pipeline.png
├── data/
│   └── README.md
├── notebooks/
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   └── inference/
├── api/
├── dashboard/
├── pipelines/
├── requirements.txt
└── .gitignore
```

Do not upload restricted or sensitive raw datasets. If the METAR data or any project artefacts cannot be redistributed, provide instructions or source references instead of committing the data.

## Limitations and Future Work

The current work has several limitations that should be considered before operational adoption:

- **METAR-only inputs:** Surface observations cannot capture weather systems developing far from the airport. NWP and satellite data could provide additional context.
- **Fog-event scarcity:** Only 710 fog events were available across the ten-year period, limiting the diversity of rare-event examples.
- **False alarms:** The recall-focused fog threshold produces many false positives and requires further calibration with forecaster feedback.
- **Wind gust target:** The source data contained no observed gust coverage; the reported gust result uses a synthetic proxy.
- **Operational comparison:** A direct head-to-head evaluation against issued IMD TAF records was not completed in the report.
- **Forecast horizon:** The main evaluation focuses on the six-hour forecast endpoint; operational use may require reliable intermediate hourly forecasts.
- **Extreme events:** The system has not been stress-tested on cyclone-scale events.

Potential future work includes adding NWP or satellite-derived features, expanding rare fog-event coverage, evaluating alert thresholds with forecasters, producing calibrated uncertainty estimates, and validating forecasts against operational TAF records.

## Acknowledgement

This project was undertaken in the context of a problem statement from **Meteorological Watch Office (MWO), Mumbai, India Meteorological Department (IMD)**.

The project report lists **Aryan Maurya and Mayank Upadhyay** as principal investigators.

---

<div align="center">

**ENDEAVOUR 1 — Six-Hour Aviation Weather Forecasting at VABB**

*Applying machine learning to aviation weather forecasting and low-visibility risk analysis.*

</div>
