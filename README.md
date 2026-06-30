# PJM West Hourly Energy Consumption Forecast (P679)

## Overview

Streamlit deployment of a pre-trained LSTM model for hourly energy
consumption forecasting.

## Features

-   Interactive dashboard
-   30-Day forecast
-   Consumption analysis
-   Model evaluation
-   CSV export

## Installation

``` bash
pip install -r requirements.txt
```

## Run

``` bash
streamlit run app.py
```

Open: http://localhost:8501

## Files

-   app.py
-   images.json
-   requirements.txt
-   README.md

## Model

LSTM with 168-hour lookback window.

## Metrics

MAE: 59.67 RMSE: 78.18 R²: 0.9938 MAPE: 1.045%

## Deployment

Supports local deployment and Streamlit Cloud.
