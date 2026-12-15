"""
Flight Delay Prediction and Smart Travel Recommendation System
Streamlit Frontend

This app loads pre-trained, saved models (joblib) and the trained
predict_and_recommend pipeline logic. It does NOT retrain any model.

Required files in the same directory:
    - model_delay_minutes_regressor.joblib
    - model_delay_category_classifier.joblib
    - label_encoder_delay_category.joblib
    - route_avg_delay_lookup.joblib
    - PIA_2026_Advanced_Kaggle_Dataset.csv
"""

import os
import joblib
import requests
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Flight Delay Prediction & Smart Travel Recommendation System",
    page_icon="airplane",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# GLOBAL STYLING
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main { background-color: #f5f7fa; }

    .project-title {
        font-size: 2.3rem;
        font-weight: 700;
        color: #1f3864;
        margin-bottom: 0.2rem;
    }
    .project-subtitle {
        font-size: 1.05rem;
        color: #445566;
        margin-bottom: 1.2rem;
    }
    .section-header {
        font-size: 1.3rem;
        font-weight: 600;
        color: #1f3864;
        border-left: 5px solid #1f3864;
        padding-left: 10px;
        margin-top: 1.5rem;
        margin-bottom: 0.8rem;
    }
    .info-card {
        background-color: #ffffff;
        border: 1px solid #e0e4e8;
        border-radius: 10px;
        padding: 18px 22px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        margin-bottom: 14px;
    }
    .metric-card {
        background-color: #ffffff;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        border: 1px solid #e0e4e8;
        box-shadow: 0 1px 4px rgba(0,0,0,0.07);
    }
    .metric-label {
        font-size: 0.85rem;
        color: #667788;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .metric-value {
        font-size: 1.9rem;
        font-weight: 700;
        color: #1f3864;
        margin-top: 4px;
    }
    .risk-badge {
        display: inline-block;
        padding: 6px 18px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.95rem;
        color: #ffffff;
    }
    .recommendation-box {
        background-color: #ffffff;
        border-left: 5px solid #1f3864;
        border-radius: 8px;
        padding: 18px 22px;
        font-size: 1.02rem;
        line-height: 1.55;
        color: #2b2b2b;
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    .footer-note {
        text-align: center;
        color: #8a97a5;
        font-size: 0.82rem;
        margin-top: 2.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# CONSTANTS
# --------------------------------------------------------------------------
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

REGRESSOR_PATH = os.path.join(MODEL_DIR, "model_delay_minutes_regressor.joblib")
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "model_delay_category_classifier.joblib")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder_delay_category.joblib")
ROUTE_STATS_PATH = os.path.join(MODEL_DIR, "route_avg_delay_lookup.joblib")
DATASET_PATH = os.path.join(MODEL_DIR, "PIA_2026_Advanced_Kaggle_Dataset.csv")

CATEGORICAL_FEATURES = [
    "Departure_City", "Arrival_City", "Route_Type", "Aircraft_Type",
    "Weather_Condition", "Month", "Day_of_Week"
]
NUMERIC_FEATURES = [
    "Flight_Duration_Minutes", "Passengers", "Seat_Capacity", "Load_Factor_%",
    "Ticket_Price_USD", "Fuel_Consumption_Liters", "CO2_Emissions_kg",
    "Feedback_Sentiment", "Is_Weekend", "Is_Bad_Weather", "Route_Avg_Delay_Hist"
]

RISK_COLORS = {
    "No Delay": "#2e7d32",
    "Minor": "#f9a825",
    "Moderate": "#ef6c00",
    "Severe": "#c62828",
}

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# --------------------------------------------------------------------------
# CACHED LOADERS (models are loaded once, never retrained)
# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained models...")
def load_models():
    missing = [
        path for path in
        [REGRESSOR_PATH, CLASSIFIER_PATH, LABEL_ENCODER_PATH, ROUTE_STATS_PATH]
        if not os.path.exists(path)
    ]
    if missing:
        return None, missing

    regressor = joblib.load(REGRESSOR_PATH)
    classifier = joblib.load(CLASSIFIER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    route_stats = joblib.load(ROUTE_STATS_PATH)

    return {
        "regressor": regressor,
        "classifier": classifier,
        "label_encoder": label_encoder,
        "route_stats": route_stats,
    }, []


@st.cache_data(show_spinner="Loading reference dataset...")
def load_dataset():
    if not os.path.exists(DATASET_PATH):
        return None
    data = pd.read_csv(DATASET_PATH)
    return data


# --------------------------------------------------------------------------
# CORE LOGIC (mirrors the trained predict_and_recommend pipeline)
# --------------------------------------------------------------------------
def get_aircraft_profile(aircraft_type, reference_df, global_defaults):
    """
    Passengers don't know an aircraft's seat capacity, typical load, fuel burn,
    or emissions. These operational values are estimated automatically from
    historical averages for the selected aircraft type, so the model still
    receives the inputs it was trained on without asking the passenger for
    airline-side data.
    """
    subset = reference_df[reference_df["Aircraft_Type"] == aircraft_type]
    if subset.empty:
        return global_defaults

    return {
        "seat_capacity": float(subset["Seat_Capacity"].mean()),
        "passengers": float(subset["Passengers"].mean()),
        "fuel_consumption_liters": float(subset["Fuel_Consumption_Liters"].mean()),
        "co2_emissions_kg": float(subset["CO2_Emissions_kg"].mean()),
    }


def find_alternatives(departure_city, arrival_city, reference_df, top_n=3):
    route_mask = (
        (reference_df["Departure_City"] == departure_city) &
        (reference_df["Arrival_City"] == arrival_city)
    )
    same_route = reference_df[route_mask]

    if same_route.empty:
        return pd.DataFrame(columns=["Aircraft_Type", "mean", "count"]), []

    alt_by_aircraft = (
        same_route.groupby("Aircraft_Type")["Delay_Minutes"]
        .agg(["mean", "count"])
        .reset_index()
        .sort_values("mean")
    )

    hub_cities = ["Dubai", "Doha", "Jeddah"]
    alt_hubs = [h for h in hub_cities if h not in (departure_city, arrival_city)]

    return alt_by_aircraft.head(top_n), alt_hubs


def generate_with_template(departure_city, arrival_city, weather_condition,
                            predicted_delay, predicted_category,
                            alt_aircraft_df, alt_hubs):
    lines = []
    lines.append(f"Flight Insight: {departure_city} to {arrival_city}")
    lines.append(f"Predicted delay: approximately {predicted_delay:.0f} minutes | Risk level: {predicted_category}")
    lines.append("")

    if predicted_category in ("Severe", "Moderate"):
        lines.append(
            f"This flight is predicted to run {predicted_category.lower()} delays, "
            f"partly influenced by current '{weather_condition}' conditions on this route. "
            f"If you have a connecting flight with under 90 minutes of buffer, "
            f"we recommend contacting the airline about rebooking onto a later "
            f"connection or a different routing."
        )
        if not alt_aircraft_df.empty:
            best_row = alt_aircraft_df.iloc[0]
            lines.append(
                f"Historically, flights on this route using a "
                f"{best_row['Aircraft_Type']} have averaged "
                f"{best_row['mean']:.0f} minutes of delay (n={int(best_row['count'])} flights), "
                f"which is comparatively better -- worth requesting if rebooking."
            )
        if alt_hubs:
            lines.append(
                f"If direct options remain limited, consider a routing via "
                f"{', '.join(alt_hubs[:2])}, which can offer more frequent alternate "
                f"connections on this corridor."
            )
        lines.append(
            "We suggest arriving at the airport earlier than usual and enabling "
            "flight status notifications for real-time updates."
        )
    elif predicted_category == "Minor":
        lines.append(
            "A short delay is predicted. No rebooking action is likely needed, "
            "but keep some buffer if you have a tight connection."
        )
    else:
        lines.append(
            "This flight is predicted to depart on time. No action needed -- "
            "have a smooth trip."
        )

    return "\n".join(lines)


def generate_with_gemini(prompt, api_key):
    if not api_key:
        return None
    try:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.0-flash:generateContent?key={api_key}"
        )
        resp = requests.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=15,
        )
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return None


def predict_and_recommend(models, reference_df, global_avg_delay, global_defaults, use_llm, gemini_api_key,
                           departure_city, arrival_city, route_type, aircraft_type,
                           weather_condition, month, day_of_week, flight_duration_minutes,
                           ticket_price_usd):

    profile = get_aircraft_profile(aircraft_type, reference_df, global_defaults)
    passengers = profile["passengers"]
    seat_capacity = profile["seat_capacity"]
    fuel_consumption_liters = profile["fuel_consumption_liters"]
    co2_emissions_kg = profile["co2_emissions_kg"]
    load_factor = round(100 * passengers / seat_capacity, 2)

    route_key = f"{departure_city}_{arrival_city}"
    route_stats = models["route_stats"]
    hist_delay = route_stats.get(route_key, global_avg_delay)

    row = pd.DataFrame([{
        "Departure_City": departure_city, "Arrival_City": arrival_city,
        "Route_Type": route_type, "Aircraft_Type": aircraft_type,
        "Weather_Condition": weather_condition, "Month": month, "Day_of_Week": day_of_week,
        "Flight_Duration_Minutes": flight_duration_minutes, "Passengers": passengers,
        "Seat_Capacity": seat_capacity, "Load_Factor_%": load_factor,
        "Ticket_Price_USD": ticket_price_usd, "Fuel_Consumption_Liters": fuel_consumption_liters,
        "CO2_Emissions_kg": co2_emissions_kg,
        "Feedback_Sentiment": 0,
        "Is_Weekend": int(day_of_week in ("Saturday", "Sunday")),
        "Is_Bad_Weather": int(weather_condition in ("Storm", "Fog", "Rain")),
        "Route_Avg_Delay_Hist": hist_delay,
    }])[CATEGORICAL_FEATURES + NUMERIC_FEATURES]

    predicted_delay = float(models["regressor"].predict(row)[0])
    predicted_delay = max(predicted_delay, 0.0)

    predicted_category_encoded = models["classifier"].predict(row)
    predicted_category = models["label_encoder"].inverse_transform(predicted_category_encoded)[0]

    alt_aircraft_df, alt_hubs = find_alternatives(departure_city, arrival_city, reference_df)

    recommendation = None
    source = "template_fallback"

    if use_llm:
        prompt = (
            f"You are a helpful airline travel assistant. A passenger is flying from "
            f"{departure_city} to {arrival_city} in {weather_condition} weather, on a "
            f"{aircraft_type}. A machine learning model predicts a delay of about "
            f"{predicted_delay:.0f} minutes, classified as '{predicted_category}' risk. "
            f"Historical data for this route by aircraft type: {alt_aircraft_df.to_dict('records')}. "
            f"Write a short, friendly 3-4 sentence travel recommendation: mention the predicted "
            f"delay and risk level, advise whether they should consider rebooking or adjusting "
            f"connection plans, and reference a better historical alternative if one stands out. "
            f"Keep it practical and concise, no markdown formatting."
        )
        recommendation = generate_with_gemini(prompt, gemini_api_key)
        if recommendation:
            source = "gemini_llm"

    if not recommendation:
        recommendation = generate_with_template(
            departure_city, arrival_city, weather_condition,
            predicted_delay, predicted_category, alt_aircraft_df, alt_hubs
        )

    return {
        "predicted_delay_minutes": round(predicted_delay, 1),
        "predicted_category": predicted_category,
        "recommendation": recommendation,
        "recommendation_source": source,
    }


# --------------------------------------------------------------------------
# VALIDATION
# --------------------------------------------------------------------------
def validate_inputs(departure_city, arrival_city, flight_duration_minutes, ticket_price_usd):
    errors = []

    if departure_city == arrival_city:
        errors.append("Departure City and Arrival City cannot be the same.")
    if flight_duration_minutes <= 0:
        errors.append("Flight Duration must be greater than 0 minutes.")
    if ticket_price_usd <= 0:
        errors.append("Ticket Price must be greater than 0.")

    return errors


# --------------------------------------------------------------------------
# LOAD MODELS AND DATA
# --------------------------------------------------------------------------
models, missing_files = load_models()
reference_df = load_dataset()

# --------------------------------------------------------------------------
# HEADER
# --------------------------------------------------------------------------
st.markdown('<div class="project-title">Flight Delay Prediction and Smart Travel Recommendation System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="project-subtitle">'
    "A Machine Learning system with Generative AI integration that predicts flight delays "
    "and provides intelligent alternate route and rebooking recommendations, helping "
    "passengers make informed travel decisions. Domain: Transportation."
    '</div>',
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### System Status")

    if models is None:
        st.error("Trained model files not found.")
        st.caption("Missing files:")
        for m in missing_files:
            st.caption(f"- {os.path.basename(m)}")
    else:
        st.success("Trained models loaded successfully.")

    if reference_df is None:
        st.error("Reference dataset not found.")
    else:
        st.success(f"Reference dataset loaded ({len(reference_df)} records).")

    st.markdown("---")
    st.markdown("### GenAI Configuration")
    use_llm = st.checkbox("Generate recommendation using Gemini LLM", value=False)
    gemini_api_key = st.text_input(
        "Gemini API Key",
        type="password",
        help="Get a free key from https://aistudio.google.com/apikey. "
             "If left empty or the request fails, an offline recommendation "
             "template is used automatically.",
    )
    if not gemini_api_key:
        gemini_api_key = os.environ.get("GEMINI_API_KEY", "")

    st.markdown("---")
    st.markdown("### About")
    st.caption(
        "This interface loads pre-trained models only. No training occurs "
        "when the app runs."
    )

if models is None or reference_df is None:
    st.warning("The application cannot proceed until the required model and dataset files are available in the app directory.")
    st.stop()

global_avg_delay = float(reference_df["Delay_Minutes"].mean())
global_defaults = {
    "seat_capacity": float(reference_df["Seat_Capacity"].mean()),
    "passengers": float(reference_df["Passengers"].mean()),
    "fuel_consumption_liters": float(reference_df["Fuel_Consumption_Liters"].mean()),
    "co2_emissions_kg": float(reference_df["CO2_Emissions_kg"].mean()),
}

city_options = sorted(
    set(reference_df["Departure_City"].unique()) | set(reference_df["Arrival_City"].unique())
)
route_type_options = sorted(reference_df["Route_Type"].unique())
aircraft_options = sorted(reference_df["Aircraft_Type"].unique())
weather_options = sorted(reference_df["Weather_Condition"].unique())

# --------------------------------------------------------------------------
# INPUT FORM
# --------------------------------------------------------------------------
st.markdown('<div class="section-header">Flight Information</div>', unsafe_allow_html=True)
st.caption(
    "Enter the details from your ticket or booking confirmation. "
    "Operational data such as aircraft load and fuel usage is estimated "
    "automatically and does not need to be entered."
)

with st.form("flight_delay_form"):
    with st.container():
        st.markdown('<div class="info-card">', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            departure_city = st.selectbox("Departure City", city_options, index=0)
            route_type = st.selectbox("Route Type", route_type_options)
            month = st.selectbox("Month of Travel", MONTHS)
            flight_duration_minutes = st.number_input("Flight Duration (minutes)", min_value=1, max_value=1440, value=120, step=5)
        with col2:
            arrival_city = st.selectbox("Arrival City", city_options, index=min(1, len(city_options) - 1))
            aircraft_type = st.selectbox("Aircraft Type", aircraft_options)
            day_of_week = st.selectbox("Day of Week", DAYS)
            ticket_price_usd = st.number_input("Ticket Price (USD)", min_value=1, max_value=100000, value=500, step=10)

        weather_condition = st.selectbox("Expected Weather Condition", weather_options)

        st.markdown("</div>", unsafe_allow_html=True)

    submitted = st.form_submit_button("Predict Flight Delay", use_container_width=True)

# --------------------------------------------------------------------------
# PREDICTION AND OUTPUT
# --------------------------------------------------------------------------
if submitted:
    errors = validate_inputs(departure_city, arrival_city, flight_duration_minutes, ticket_price_usd)

    if errors:
        st.markdown('<div class="section-header">Input Validation Errors</div>', unsafe_allow_html=True)
        for e in errors:
            st.error(e)
    else:
        with st.spinner("Running prediction models..."):
            result = predict_and_recommend(
                models=models,
                reference_df=reference_df,
                global_avg_delay=global_avg_delay,
                global_defaults=global_defaults,
                use_llm=use_llm,
                gemini_api_key=gemini_api_key,
                departure_city=departure_city,
                arrival_city=arrival_city,
                route_type=route_type,
                aircraft_type=aircraft_type,
                weather_condition=weather_condition,
                month=month,
                day_of_week=day_of_week,
                flight_duration_minutes=flight_duration_minutes,
                ticket_price_usd=ticket_price_usd,
            )

        st.markdown('<div class="section-header">Prediction Results</div>', unsafe_allow_html=True)

        risk_color = RISK_COLORS.get(result["predicted_category"], "#455a64")

        r1, r2, r3 = st.columns(3)
        with r1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Predicted Delay</div>
                    <div class="metric-value">{result['predicted_delay_minutes']} min</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Delay Category</div>
                    <div class="metric-value">{result['predicted_category']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Risk Level</div>
                    <br>
                    <span class="risk-badge" style="background-color: {risk_color};">
                        {result['predicted_category']}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">Travel Recommendation</div>', unsafe_allow_html=True)

        recommendation_html = result["recommendation"].replace("\n", "<br>")
        st.markdown(
            f'<div class="recommendation-box">{recommendation_html}</div>',
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        source_label = "Generated by Gemini LLM" if result["recommendation_source"] == "gemini_llm" else "Generated by offline recommendation template"
        st.caption(f"Recommendation Source: {source_label}")

# --------------------------------------------------------------------------
# FOOTER
# --------------------------------------------------------------------------
st.markdown(
    '<div class="footer-note">'
    "Flight Delay Prediction and Smart Travel Recommendation System | "
    "Machine Learning with GenAI (Python) Internship Project | Domain: Transportation"
    '</div>',
    unsafe_allow_html=True,
)