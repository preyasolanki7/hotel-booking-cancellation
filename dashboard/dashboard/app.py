import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Cancellation Risk", layout="wide")
st.title("🏨 Hotel Booking Cancellation Risk")

@st.cache_resource
def load_model():
    return joblib.load("models/xgb_pipeline.joblib")

model = load_model()
st.markdown("Enter booking details as they arrive in the PMS:")

col1, col2, col3 = st.columns(3)
with col1:
    hotel = st.selectbox("Hotel", ["Resort", "City"])
    market = st.selectbox("Market segment", ["Online TA", "Offline TA/TO", "Direct",
                                             "Groups", "Corporate", "Complementary", "Aviation"])
    deposit = st.selectbox("Deposit type", ["No Deposit", "Non Refund", "Refundable"])
with col2:
    lead = st.slider("Lead time (days)", 0, 500, 60)
    nights = st.slider("Total nights", 1, 21, 3)
    party = st.slider("Party size", 1, 10, 2)
with col3:
    adr = st.number_input("ADR (€/night)", 0.0, 500.0, 100.0)
    requests = st.slider("Special requests", 0, 5, 0)
    parking = st.selectbox("Parking requested?", [0, 1])

month_season = {"January":"Winter","February":"Winter","March":"Spring","April":"Spring",
                "May":"Spring","June":"Summer","July":"Summer","August":"Summer",
                "September":"Autumn","October":"Autumn","November":"Autumn","December":"Winter"}
month = st.selectbox("Arrival month", list(month_season.keys()), index=6)

booking = pd.DataFrame([{
    "LeadTime": lead, "ArrivalDateMonth": month, "Meal": "BB",
    "MarketSegment": market, "DistributionChannel": "TA/TO",
    "IsRepeatedGuest": 0, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0,
    "ReservedRoomType": "A", "AssignedRoomType": "A", "BookingChanges": 0,
    "DepositType": deposit, "DaysInWaitingList": 0, "CustomerType": "Transient",
    "ADR": adr, "RequiredCarParkingSpaces": parking, "TotalOfSpecialRequests": requests,
    "Hotel": hotel, "TotalNights": nights, "PartySize": party,
    "IsFamily": 0, "RoomChanged": 0, "HasAgent": 1, "HasCompany": 0,
    "Season": month_season[month], "PrevCancelRatio": 0.0,
}])

if st.button("Assess cancellation risk", type="primary"):
    proba = model.predict_proba(booking)[0, 1]
    st.metric("Cancellation probability", f"{proba:.0%}")
    if proba >= 0.6:
        st.error("HIGH RISK — consider deposit requirement or proactive outreach")
    elif proba >= 0.35:
        st.warning("MEDIUM RISK — reminder email recommended")
    else:
        st.info("LOW RISK — no action needed")