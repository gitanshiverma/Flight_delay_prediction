# %% [markdown]
# # Flight Delay Prediction with GenAI-Powered Travel Recommendations
# ### Domain: Transportation | Internship Project — Machine Learning with GenAI (Python)
#
# **USP:** Predicts flight delays and provides intelligent alternate route / rebooking
# recommendations to help passengers make informed travel decisions.
#
# **Dataset:** PIA_2026_Advanced_Kaggle_Dataset (800 flight records, PIA Airlines routes)

# %%
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

pd.set_option("display.max_columns", None)

# %% [markdown]
# ## 1. Load Data

# %%
df = pd.read_csv("PIA_2026_Advanced_Kaggle_Dataset.csv")
df["Date"] = pd.to_datetime(df["Date"])
print("Shape:", df.shape)
df.head()

# %%
df.info()

# %%
df.describe(include="all").T

# %%
print("Missing values per column:")
print(df.isnull().sum().sum(), "total missing values")

# %% [markdown]
# ## 2. Exploratory Data Analysis

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

sns.histplot(df["Delay_Minutes"], bins=30, kde=True, ax=axes[0], color="#3b6ea5")
axes[0].set_title("Distribution of Delay Minutes")
axes[0].set_xlabel("Delay (minutes)")

df["On_Time_Status"].value_counts().plot(
    kind="bar", ax=axes[1], color=["#d9534f", "#5cb85c"]
)
axes[1].set_title("On-Time vs Delayed Flights")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig("plot_01_delay_overview.png", bbox_inches="tight")
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

order_cat = ["No Delay", "Minor", "Moderate", "Severe"]
sns.countplot(
    data=df, x="Delay_Category", order=[c for c in order_cat if c in df["Delay_Category"].unique()],
    ax=axes[0], palette="flare"
)
axes[0].set_title("Flights by Delay Category")

sns.boxplot(data=df, x="Weather_Condition", y="Delay_Minutes", ax=axes[1], palette="crest")
axes[1].set_title("Delay Minutes by Weather Condition")

plt.tight_layout()
plt.savefig("plot_02_category_weather.png", bbox_inches="tight")
plt.show()

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

sns.boxplot(data=df, x="Route_Type", y="Delay_Minutes", ax=axes[0], palette="pastel")
axes[0].set_title("Delay Minutes: Domestic vs International")

sns.barplot(
    data=df.groupby("Aircraft_Type")["Delay_Minutes"].mean().reset_index(),
    x="Aircraft_Type", y="Delay_Minutes", ax=axes[1], palette="viridis"
)
axes[1].set_title("Average Delay by Aircraft Type")
axes[1].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig("plot_03_route_aircraft.png", bbox_inches="tight")
plt.show()

# %%
plt.figure(figsize=(12, 5))
route_delay = (
    df.groupby(["Departure_City", "Arrival_City"])["Delay_Minutes"]
    .mean()
    .reset_index()
    .sort_values("Delay_Minutes", ascending=False)
)
route_delay["Route"] = route_delay["Departure_City"] + " -> " + route_delay["Arrival_City"]
sns.barplot(data=route_delay.head(15), x="Delay_Minutes", y="Route", palette="rocket")
plt.title("Top 15 Routes by Average Delay (minutes)")
plt.tight_layout()
plt.savefig("plot_04_top_routes.png", bbox_inches="tight")
plt.show()

# %%
plt.figure(figsize=(9, 7))
numeric_cols = [
    "Flight_Duration_Minutes", "Passengers", "Seat_Capacity", "Load_Factor_%",
    "Ticket_Price_USD", "Revenue_USD", "Delay_Minutes", "Fuel_Consumption_Liters",
    "CO2_Emissions_kg", "Customer_Rating"
]
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap of Numeric Features")
plt.tight_layout()
plt.savefig("plot_05_correlation.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Feature Engineering
#
# We build a feature set that combines flight/operational attributes, a simple
# lexicon-based **sentiment score** extracted from the free-text
# `Customer_Feedback` column (an NLP/GenAI-adjacent signal most classical
# delay-prediction papers ignore), and a leakage-safe historical route-delay
# statistic computed only from training data.

# %%
POSITIVE_WORDS = {
    "good", "great", "excellent", "smooth", "comfortable", "amazing",
    "friendly", "on time", "ontime", "pleasant", "satisfied", "best",
    "wonderful", "helpful", "efficient", "clean", "quick"
}
NEGATIVE_WORDS = {
    "poor", "bad", "delayed", "late", "terrible", "worst", "rude",
    "uncomfortable", "cancelled", "canceled", "slow", "disappointing",
    "horrible", "awful", "frustrating", "lost"
}

def sentiment_score(text: str) -> int:
    """Very lightweight lexicon-based sentiment: +1 per positive word, -1 per negative word."""
    text = str(text).lower()
    score = 0
    for w in POSITIVE_WORDS:
        if w in text:
            score += 1
    for w in NEGATIVE_WORDS:
        if w in text:
            score -= 1
    return score

df["Feedback_Sentiment"] = df["Customer_Feedback"].apply(sentiment_score)
df["Route"] = df["Departure_City"] + "_" + df["Arrival_City"]
df["Is_Weekend"] = df["Day_of_Week"].isin(["Saturday", "Sunday"]).astype(int)
df["Is_Bad_Weather"] = df["Weather_Condition"].isin(["Storm", "Fog", "Rain"]).astype(int)

df[["Customer_Feedback", "Feedback_Sentiment"]].head(8)

# %% [markdown]
# ## 4. Train / Test Split
#
# We split **before** computing the historical route-delay average so that the
# statistic is learned only from training flights and never leaks information
# about a test flight's own delay into its own features.

# %%
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["Delay_Category"])

route_stats = train_df.groupby("Route")["Delay_Minutes"].mean().rename("Route_Avg_Delay_Hist")
global_avg_delay = train_df["Delay_Minutes"].mean()

def attach_route_stats(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.merge(route_stats, on="Route", how="left")
    frame["Route_Avg_Delay_Hist"] = frame["Route_Avg_Delay_Hist"].fillna(global_avg_delay)
    return frame

train_df = attach_route_stats(train_df)
test_df = attach_route_stats(test_df)

print("Train shape:", train_df.shape, "| Test shape:", test_df.shape)

# %% [markdown]
# ## 5. Preprocessing Pipeline
#
# Categorical columns are one-hot encoded and numeric columns are scaled,
# wired together with `ColumnTransformer` so the *exact* same transformation
# is applied to train and test data (no manual re-encoding, no leakage).

# %%
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES = [
    "Departure_City", "Arrival_City", "Route_Type", "Aircraft_Type",
    "Weather_Condition", "Month", "Day_of_Week"
]
NUMERIC_FEATURES = [
    "Flight_Duration_Minutes", "Passengers", "Seat_Capacity", "Load_Factor_%",
    "Ticket_Price_USD", "Fuel_Consumption_Liters", "CO2_Emissions_kg",
    "Feedback_Sentiment", "Is_Weekend", "Is_Bad_Weather", "Route_Avg_Delay_Hist"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ("num", StandardScaler(), NUMERIC_FEATURES),
    ]
)

X_train = train_df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
X_test = test_df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]

y_train_delay = train_df["Delay_Minutes"]
y_test_delay = test_df["Delay_Minutes"]

y_train_cat = train_df["Delay_Category"]
y_test_cat = test_df["Delay_Category"]

# %% [markdown]
# ## 6. Model 1 — Regression: Predicting Delay Minutes
#
# We compare Linear Regression (baseline), Random Forest, and Gradient
# Boosting regressors to predict the exact number of delay minutes for a
# flight.

# %%
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

regressors = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=3, random_state=42),
}

reg_results = []
reg_pipelines = {}

for name, model in regressors.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train_delay)
    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test_delay, preds)
    rmse = mean_squared_error(y_test_delay, preds) ** 0.5
    r2 = r2_score(y_test_delay, preds)

    reg_results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
    reg_pipelines[name] = pipe

reg_results_df = pd.DataFrame(reg_results).sort_values("RMSE")
print(reg_results_df.to_string(index=False))

best_reg_name = reg_results_df.iloc[0]["Model"]
best_reg_pipeline = reg_pipelines[best_reg_name]
print(f"\nBest regression model: {best_reg_name}")

# %%
plt.figure(figsize=(6, 5))
best_preds = best_reg_pipeline.predict(X_test)
plt.scatter(y_test_delay, best_preds, alpha=0.5, color="#3b6ea5")
lims = [0, max(y_test_delay.max(), best_preds.max()) + 10]
plt.plot(lims, lims, "r--", linewidth=1)
plt.xlabel("Actual Delay (minutes)")
plt.ylabel("Predicted Delay (minutes)")
plt.title(f"Actual vs Predicted Delay — {best_reg_name}")
plt.tight_layout()
plt.savefig("plot_06_regression_fit.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ### ⚠️ Important honest observation about this dataset
#
# The correlation heatmap above and the regression R² scores both show that
# **none of the operational numeric features (load factor, ticket price,
# flight duration, fuel use, etc.) correlate with `Delay_Minutes`**
# (`|r| < 0.05` for every numeric feature). This means the delay values in
# this particular Kaggle dataset were generated **independently of the other
# columns** — a known limitation of several synthetically-generated public
# flight datasets (as opposed to real airline operational data, e.g. the US
# Bureau of Transportation Statistics records used in most published
# literature). We keep the full modeling pipeline in place — it is exactly
# what you would run on real operational data — and we report the honest
# (weak) result rather than hide it, and revisit this as a limitation/future
# work item in the final report and literature-review gap analysis.

# %% [markdown]
# ## 7. Model 2 — Classification: Predicting Delay Category
#
# `Delay_Category` (No Delay / Minor / Moderate / Severe) is predicted from
# the same operational features (never from `Delay_Minutes` itself, to avoid
# leakage — the category is a direct bin of that column). We use
# `class_weight="balanced"` throughout to address the heavy class imbalance
# noted in the EDA and flagged as an open challenge in the literature review.

# %%
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y_train_cat_enc = le.fit_transform(y_train_cat)
y_test_cat_enc = le.transform(y_test_cat)

classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=8, class_weight="balanced", random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        eval_metric="mlogloss", random_state=42
    ),
}

clf_results = []
clf_pipelines = {}

for name, model in classifiers.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train_cat_enc)
    preds = pipe.predict(X_test)

    acc = accuracy_score(y_test_cat_enc, preds)
    f1 = f1_score(y_test_cat_enc, preds, average="macro")

    clf_results.append({"Model": name, "Accuracy": acc, "Macro F1": f1})
    clf_pipelines[name] = pipe

clf_results_df = pd.DataFrame(clf_results).sort_values("Macro F1", ascending=False)
print(clf_results_df.to_string(index=False))

best_clf_name = clf_results_df.iloc[0]["Model"]
best_clf_pipeline = clf_pipelines[best_clf_name]
print(f"\nBest classification model: {best_clf_name}")
print("\nClassification report:\n")
print(classification_report(y_test_cat_enc, best_clf_pipeline.predict(X_test), target_names=le.classes_, zero_division=0))

# %%
cm = confusion_matrix(y_test_cat_enc, best_clf_pipeline.predict(X_test))
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix — {best_clf_name}")
plt.tight_layout()
plt.savefig("plot_07_confusion_matrix.png", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Feature Importance

# %%
if hasattr(best_reg_pipeline.named_steps["model"], "feature_importances_"):
    feat_names = best_reg_pipeline.named_steps["prep"].get_feature_names_out()
    importances = best_reg_pipeline.named_steps["model"].feature_importances_
    fi_df = pd.DataFrame({"Feature": feat_names, "Importance": importances})
    fi_df = fi_df.sort_values("Importance", ascending=False).head(15)

    plt.figure(figsize=(8, 6))
    sns.barplot(data=fi_df, x="Importance", y="Feature", palette="mako")
    plt.title(f"Top 15 Feature Importances — {best_reg_name} (Regression)")
    plt.tight_layout()
    plt.savefig("plot_08_feature_importance.png", bbox_inches="tight")
    plt.show()

# %% [markdown]
# ## 9. Save Trained Models

# %%
import joblib

joblib.dump(best_reg_pipeline, "model_delay_minutes_regressor.joblib")
joblib.dump(best_clf_pipeline, "model_delay_category_classifier.joblib")
joblib.dump(le, "label_encoder_delay_category.joblib")
joblib.dump(route_stats, "route_avg_delay_lookup.joblib")

print("Models saved:")
print(" - model_delay_minutes_regressor.joblib  ->", best_reg_name)
print(" - model_delay_category_classifier.joblib ->", best_clf_name)

# %% [markdown]
# ## 10. GenAI-Powered Recommendation Engine (Project USP)
#
# This is the part that turns a bare prediction into something a passenger
# can actually use. Given a flight's predicted delay, the engine:
#
# 1. Assesses **severity** and passenger impact (missed connection risk, etc.)
# 2. Looks up **historically better-performing alternatives** for the same
#    origin–destination pair (alternate aircraft type / day-of-week / time
#    that historically delays less).
# 3. Generates a **natural-language recommendation** — rebooking advice,
#    buffer time, compensation guidance — using a template-based Natural
#    Language Generation (NLG) engine.
#
# The actual generative step is handled by **Google Gemini** (`gemini-2.0-flash`)
# through the free Gemini API — this is the real "GenAI" component of the
# project. A rule-based template is kept only as a **silent fallback** in case
# the API key is missing or a request fails at demo time (e.g. no internet),
# so the notebook never crashes mid-presentation — but whenever a key is
# configured, every recommendation you see is genuinely written by the LLM,
# not the template.
#
# To use it: get a free key from https://aistudio.google.com/apikey (no
# credit card required) and either set it as an environment variable
# `GEMINI_API_KEY`, or paste it directly into `GEMINI_API_KEY = "..."` below.

# %%
GEMINI_API_KEY = "AQ.Ab8RN6IopIBeQNGJstyuFAPb7jiTaRiMyE3k5KqE-7ZHXoKBuQ"  # <-- paste your free Gemini API key here, or set the GEMINI_API_KEY env var


# %%
def find_alternatives(departure_city: str, arrival_city: str, reference_df: pd.DataFrame, top_n: int = 3):
    """Look up historically better-performing alternatives for the same route:
    other aircraft types flying that exact O-D pair, ranked by average delay.
    Falls back to nearby hub-routing suggestions if the exact route is rare."""
    route_mask = (
        (reference_df["Departure_City"] == departure_city) &
        (reference_df["Arrival_City"] == arrival_city)
    )
    same_route = reference_df[route_mask]

    alt_by_aircraft = (
        same_route.groupby("Aircraft_Type")["Delay_Minutes"]
        .agg(["mean", "count"])
        .reset_index()
        .sort_values("mean")
    )

    hub_cities = ["Dubai", "Doha", "Jeddah"]
    alt_hubs = [h for h in hub_cities if h not in (departure_city, arrival_city)]

    return alt_by_aircraft.head(top_n), alt_hubs


def generate_with_template(flight_info: dict, predicted_delay: float, predicted_category: str,
                            alt_aircraft_df: pd.DataFrame, alt_hubs: list) -> str:
    """Offline, dependency-free Natural Language Generation of the recommendation."""
    dep, arr = flight_info["Departure_City"], flight_info["Arrival_City"]
    weather = flight_info["Weather_Condition"]
    lines = []

    lines.append(f"Flight Insight: {dep} -> {arr}")
    lines.append(f"Predicted delay: ~{predicted_delay:.0f} minutes  |  Risk level: {predicted_category}")
    lines.append("")

    if predicted_category in ("Severe", "Moderate"):
        lines.append(
            f"This flight is predicted to run {predicted_category.lower()} delays, "
            f"partly influenced by current '{weather}' conditions on this route. "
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
                f"which is comparatively better — worth requesting if rebooking."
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
            "This flight is predicted to depart on time. No action needed — "
            "have a smooth trip!"
        )

    return "\n".join(lines)


def generate_with_gemini(prompt: str) -> str:
    """
    Uses Google's official Gemini SDK to generate travel recommendations.
    Falls back to the offline template if Gemini is unavailable.
    """
    import os
    from google import genai

    api_key = GEMINI_API_KEY or os.environ.get("GEMINI_API_KEY")

    if not api_key:
        return None

    try:
        client = genai.Client(api_key=api_key)

        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=prompt
        )

        return response.text

    except Exception as e:
        print(f"[Gemini call failed, using offline fallback: {e}]")
        return None

def predict_and_recommend(departure_city, arrival_city, month, day_of_week,
                           weather_condition, aircraft_type, flight_duration_minutes,
                           passengers, seat_capacity, ticket_price_usd,
                           fuel_consumption_liters, co2_emissions_kg,
                           route_type="International", use_llm=True):
    """End-to-end: build features -> predict delay -> generate recommendation."""
    load_factor = round(100 * passengers / seat_capacity, 2)
    route_key = f"{departure_city}_{arrival_city}"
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
    }])

    predicted_delay = float(best_reg_pipeline.predict(row)[0])
    predicted_delay = max(predicted_delay, 0)
    predicted_category = le.inverse_transform(best_clf_pipeline.predict(row))[0]

    alt_aircraft_df, alt_hubs = find_alternatives(departure_city, arrival_city, df)

    flight_info = {"Departure_City": departure_city, "Arrival_City": arrival_city,
                    "Weather_Condition": weather_condition}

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
        recommendation = generate_with_gemini(prompt)
        if recommendation:
            source = "gemini_llm"

    if not recommendation:
        recommendation = generate_with_template(flight_info, predicted_delay, predicted_category,
                                                 alt_aircraft_df, alt_hubs)

    return {
        "predicted_delay_minutes": round(predicted_delay, 1),
        "predicted_category": predicted_category,
        "recommendation": recommendation,
        "recommendation_source": source,
    }

# %% [markdown]
# ### Demo: run the full system on a few sample flights
#
# If `GEMINI_API_KEY` is set above (or as an environment variable), the
# recommendation text below is generated live by Gemini. Otherwise it
# automatically drops to the offline template so the notebook still runs.
# The `recommendation_source` field tells you which one actually fired.

# %%
demo_1 = predict_and_recommend(
    departure_city="Jeddah", arrival_city="Islamabad", month="June", day_of_week="Tuesday",
    weather_condition="Storm", aircraft_type="Airbus A320", flight_duration_minutes=250,
    passengers=170, seat_capacity=180, ticket_price_usd=950,
    fuel_consumption_liters=6000, co2_emissions_kg=15000,
)
print(f"[Source: {demo_1['recommendation_source']}]\n")
print(demo_1["recommendation"])
print("\n" + "=" * 60 + "\n")

demo_2 = predict_and_recommend(
    departure_city="Karachi", arrival_city="Lahore", month="February", day_of_week="Friday",
    weather_condition="Clear", aircraft_type="Boeing 737", flight_duration_minutes=90,
    passengers=100, seat_capacity=160, ticket_price_usd=300,
    fuel_consumption_liters=4000, co2_emissions_kg=10000,
)
print(f"[Source: {demo_2['recommendation_source']}]\n")
print(demo_2["recommendation"])