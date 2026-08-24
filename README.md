# Electricity Theft Detection System

A modern Streamlit dashboard for the supplied electricity-consumption theft-detection project.

## Project structure

```text
Electricity_Theft_Detection/
├── Assets/
│   ├── Electricity_Theft_Detection_Irshan_Ullah.pdf
│   ├── electric-theft-detection(2).ipynb
│   ├── electricity_theft_model.joblib
│   └── data.csv.zip
├── main.py
├── requirements.txt
└── README.md
```

## Stage 1 — Assets

The four project artifacts are kept together in `Assets/`: the SRS, original notebook, trained model artifact, and supplied dataset archive.

The model artifact is a leakage-safe stratified holdout model built from consumer-level statistical/time-series features derived from the notebook's data representation. The selected model is stored with its feature contract and evaluation metrics.

## Stage 2 — Streamlit dashboard

The dashboard provides:

- Overview KPIs and risk distribution
- Consumer investigation with historical consumption charts
- Data-quality and missingness analysis
- Model performance and confusion matrix
- Searchable consumer-level risk scores
- Clear distinction between model risk and confirmed theft

## Run in PyCharm

1. Open this folder as the PyCharm project.
2. Create/select a Python virtual environment.
3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Start Streamlit:

```bash
streamlit run main.py
```

The supplied dataset is read from `Assets/data.csv.zip`, so the original archive does not need to be manually extracted.
