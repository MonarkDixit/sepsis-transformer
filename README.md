# Early Sepsis Prediction from ICU Time Series with a Transformer

Predicting sepsis onset up to 6 hours early from hourly ICU vitals and labs, using a
transformer adapted from STraTS, compared against logistic regression and XGBoost.

**Team:** Monark Dixit, Keegan Sanctis
**Course:** DATA/MSML 612, University of Maryland, Fall 2026

## Setup
    python -m venv .venv
    .venv\Scripts\Activate.ps1        # Mac/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    python scripts/download_data.py

## Data
PhysioNet/Computing in Cardiology Challenge 2019, training sets A and B (40,336 ICU patients).
Data is downloaded by the script above and is not stored in this repo.

## Credits
- Official scoring code: physionetchallenges/evaluation-2019
- Transformer adapted from STraTS (Tipirneni and Reddy, 2022): github.com/sindhura97/STraTS