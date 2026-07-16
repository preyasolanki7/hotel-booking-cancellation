# Hotel Booking Cancellation Prediction for Revenue Management

Predicting booking cancellations for two Portuguese hotels (resort + city) so revenue
managers can act early — deposits, outreach, overbooking strategy. End-to-end pipeline:
data sourcing from the original research publication, EDA, leakage-aware feature
engineering, honest temporal train/test split, model ladder (Logistic Regression →
Decision Tree → Random Forest → XGBoost), SHAP explainability, and a Streamlit
risk-scoring dashboard.

**Headline result:** XGBoost, ROC-AUC 0.852 / PR-AUC 0.816 on a 6-month held-out
future period (temporal split, no shuffle) — with a documented finding that under
honest temporal evaluation, model complexity earns a smaller margin than shuffled-split
tutorials suggest.

## Data

António, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets.*
Data in Brief, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126 (CC BY 4.0).
Raw files (H1.csv, H2.csv) obtained from the article's supplementary material —
119,390 real PMS bookings, July 2015 – August 2017.

## Run it

pip install -r requirements.txt, run notebooks 01–05 in order, then:
`streamlit run dashboard/app.py`

*Full write-up in progress.*