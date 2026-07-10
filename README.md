# Superstore Sales Forecasting & Analytics Suite

This project contains an end-to-end sales analytics, time-series forecasting, anomaly detection, and product demand segmentation pipeline based on the Superstore Sales dataset. It features a complete Jupyter analysis notebook, a multi-page interactive Streamlit dashboard, and a structured Executive Business Report.

---

## Project Folder Structure

```text
SalesForecasting_AdityaChavan/
│
├── analysis.ipynb          # Complete notebook with Tasks 1-6 (EDA, TS, Models, Clustering)
├── app.py                  # Streamlit Multi-page Interactive Dashboard (Task 7)
├── requirements.txt        # Python library dependencies
├── summary.docx            # Structured 2-page Executive Business Report (Task 8)
├── README.md               # Setup and usage documentation (this file)
├── train.csv               # Superstore sales input dataset
│
├── models/                 # Pre-trained models and configurations
│   └── (optional saved states)
│
├── figures/                # Saved charts and visualizations
│   ├── trend.png
│   ├── decomposition.png
│   ├── anomalies.png
│   ├── clusters.png
│   └── forecast.png
│
└── outputs/                # Resampled data, predictions, and model outputs
    ├── weekly_sales.csv
    ├── monthly_sales.csv
    ├── model_comparison.csv
    ├── segment_forecasts.csv
    ├── weekly_anomalies.csv
    └── product_clusters.csv
```

---

## Getting Started

### 1. Installation
To set up the environment and install all dependencies:
```bash
# Initialize a python virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install the required packages
pip install -r requirements.txt
```

### 2. Running the Analysis Notebook
The file `analysis.ipynb` contains the complete analytical workflow.
To run the notebook:
```bash
jupyter notebook analysis.ipynb
```
*Note: All output files in `outputs/` and plots in `figures/` are automatically generated during notebook execution.*

### 3. Launching the Interactive Streamlit App
To run the interactive business intelligence dashboard:
```bash
streamlit run app.py
```
This will open the dashboard in your default browser at `http://localhost:8501`.

---

## Dashboard Navigation Guide

The Streamlit application includes 4 specialized pages:
1. **Sales Overview Dashboard**: Features key financial performance indicators (Revenue, Order volume, AOV) with interactive multi-select filters for Category, Region, and Year.
2. **Forecast Explorer**: Interactive interface to select segment forecasts (Technology, Furniture, Office Supplies, West, East) and adjust the forecast horizon (1-3 months ahead). Reports the Prophet model accuracy metrics (MAE, RMSE, MAPE).
3. **Anomaly Report**: Time-series visualization highlighting weekly anomalies detected by Isolation Forest and Z-Score models, accompanied by a detailed report table explaining each spike/dip.
4. **Product Demand Segments**: 2D PCA cluster visualization showing sub-category groupings (derived from K-Means) along with a stocking strategy playbook for each cluster.

---

## Executive Key Findings

- **Top Revenue Driver**: **Technology** generated the highest total revenue (**$827,455.87**).
- **Most Consistent Region**: **East** maintained positive growth in every single year (+20.0%, +16.5%, and +17.7%).
- **Shipping Lead Time**: Averaged **3.96 days** with minimal variation by region (3.91 to 4.07 days).
- **Holiday Volatility**: November and December consistently experience severe demand shocks, generating over 30% of annual sales.
- **Forecasting Performance**: Time series-specific models (Prophet and SARIMA) out-performed XGBoost due to the high seasonality signal and small dataset size (48 months).
- **Product Groupings**: Product sub-categories were segmented into 4 demand profiles (High Volume/Volatility, High Value/Ticket, Low Volume/Volatility, and Moderate Volume/Growing), each mapped to a distinct stocking strategy.
