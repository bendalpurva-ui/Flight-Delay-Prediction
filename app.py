import joblib
from huggingface_hub import hf_hub_download
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ---------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Flight Delay Prediction",
    page_icon="✈️",
    layout="wide"
)

# ---------------------------------
# 2. LOAD MODEL AND DATASET
# ---------------------------------

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="Purvaa22/flight-delay-model",
        filename="flight_delay_model.pkl"
    )
    return joblib.load(model_path)

@st.cache_data
def load_data():
    return pd.read_csv("cleaned_flights.csv")

model = load_model()
df = load_data()

# ---------------------------------
# 3. PREPARE DATA
# ---------------------------------

df["FL_DATE"] = pd.to_datetime(
    df["FL_DATE"], errors="coerce"
)

df["CRS_DEP_TIME"] = pd.to_numeric(
    df["CRS_DEP_TIME"], errors="coerce"
)

df["DISTANCE"] = pd.to_numeric(
    df["DISTANCE"], errors="coerce"
)

df["DEP_DELAY"] = pd.to_numeric(
    df["DEP_DELAY"], errors="coerce"
)

df["MONTH"] = df["FL_DATE"].dt.month

df["DAY_OF_WEEK"] = (
    df["FL_DATE"].dt.dayofweek
)

df["DEP_HOUR"] = (
    df["CRS_DEP_TIME"] // 100
)

features = [
    "AIRLINE",
    "ORIGIN",
    "DEST",
    "DISTANCE",
    "DEP_HOUR",
    "MONTH",
    "DAY_OF_WEEK"
]

df = df.dropna(
    subset=features + ["FL_DATE", "DEP_DELAY"]
)

df = df.sort_values("FL_DATE")

df["DELAYED"] = (
    df["DEP_DELAY"] >= 15
).astype(int)

# ---------------------------------
# 4. MODEL EVALUATION
# ---------------------------------

split = int(len(df) * 0.80)

X = df[features]
y = df["DELAYED"]

X_test = X.iloc[split:]
y_test = y.iloc[split:]

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred, zero_division=0
)

recall = recall_score(
    y_test, y_pred, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, zero_division=0
)

# ---------------------------------
# 5. SIDEBAR NAVIGATION
# ---------------------------------

st.sidebar.title("✈️ Flight Analytics")

page = st.sidebar.radio(
    "Select Page",
    [
        "Dashboard",
        "Data Analysis",
        "Model Analysis",
        "Flight Prediction"
    ]
)

# ---------------------------------
# 6. WEBSITE HEADER
# ---------------------------------

st.title("✈️ Flight Delay Prediction System")

st.write(
    "Machine Learning Based Flight Delay Analysis "
    "and Prediction"
)

st.divider()

# =================================
# PAGE 1: DASHBOARD
# =================================

if page == "Dashboard":

    st.header("Project Dashboard")

    total_flights = len(df)

    delayed_flights = int(
        df["DELAYED"].sum()
    )

    on_time_flights = (
        total_flights - delayed_flights
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Flights",
        f"{total_flights:,}"
    )

    col2.metric(
        "Delayed Flights",
        f"{delayed_flights:,}"
    )

    col3.metric(
        "On-Time Flights",
        f"{on_time_flights:,}"
    )

    st.subheader("Flight Status Distribution")

    status_data = pd.DataFrame({
        "Status": ["Delayed", "On Time"],
        "Flights": [
            delayed_flights,
            on_time_flights
        ]
    })

    fig = px.pie(
        status_data,
        names="Status",
        values="Flights",
        hole=0.4,
        title="Flight Status"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

# =================================
# PAGE 2: DATA ANALYSIS
# =================================

elif page == "Data Analysis":

    st.header("Exploratory Data Analysis")

    st.subheader("Average Delay by Airline")

    airline_delay = (
        df.groupby("AIRLINE")["DEP_DELAY"]
        .mean()
        .reset_index()
    )

    fig1 = px.bar(
        airline_delay,
        x="AIRLINE",
        y="DEP_DELAY",
        title="Average Flight Delay by Airline"
    )

    st.plotly_chart(
        fig1,
        use_container_width=True
    )

    st.subheader("Average Delay by Month")

    monthly_delay = (
        df.groupby("MONTH")["DEP_DELAY"]
        .mean()
        .reset_index()
    )

    fig2 = px.bar(
        monthly_delay,
        x="MONTH",
        y="DEP_DELAY",
        title="Average Flight Delay by Month"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.subheader("Delayed vs On-Time Flights")

    status = pd.DataFrame({
        "Status": ["On Time", "Delayed"],
        "Count": [
            (df["DELAYED"] == 0).sum(),
            (df["DELAYED"] == 1).sum()
        ]
    })

    fig3 = px.bar(
        status,
        x="Status",
        y="Count",
        title="Flight Delay Comparison"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

# =================================
# PAGE 3: MODEL ANALYSIS
# =================================

elif page == "Model Analysis":

    st.header("Random Forest Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{precision * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{recall * 100:.2f}%"
    )

    col4.metric(
        "F1 Score",
        f"{f1 * 100:.2f}%"
    )

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    fig = px.imshow(
        cm,
        text_auto=True,
        x=["On Time", "Delayed"],
        y=["On Time", "Delayed"],
        title="Confusion Matrix",
        color_continuous_scale="Blues"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.write(
        "Training records:", split
    )

    st.write(
        "Testing records:", len(X_test)
    )

# =================================
# PAGE 4: FLIGHT PREDICTION
# =================================

elif page == "Flight Prediction":

    st.header("Predict Flight Delay")

    st.write(
        "Enter the flight details below."
    )

    airlines = sorted(
        df["AIRLINE"].dropna().astype(str).unique()
    )

    airports = sorted(
        set(df["ORIGIN"].dropna().astype(str).unique())
        | set(df["DEST"].dropna().astype(str).unique())
    )

    with st.form("prediction_form"):

        airline = st.selectbox(
            "Select Airline",
            airlines
        )

        col1, col2 = st.columns(2)

        origin = col1.selectbox(
            "Origin Airport",
            airports
        )

        destination = col2.selectbox(
            "Destination Airport",
            airports
        )

        distance = st.number_input(
            "Flight Distance (miles)",
            min_value=1.0,
            value=500.0
        )

        col3, col4, col5 = st.columns(3)

        hour = col3.selectbox(
            "Departure Hour",
            list(range(24))
        )

        month = col4.selectbox(
            "Month",
            list(range(1, 13))
        )

        day = col5.selectbox(
            "Day of Week",
            list(range(7)),
            format_func=lambda x: [
                "Monday", "Tuesday", "Wednesday",
                "Thursday", "Friday", "Saturday",
                "Sunday"
            ][x]
        )

        submit = st.form_submit_button(
            "Predict Flight Delay"
        )

    if submit:

        if origin == destination:

            st.error(
                "Origin and destination must be different."
            )

        else:

            flight = pd.DataFrame([{
                "AIRLINE": airline,
                "ORIGIN": origin,
                "DEST": destination,
                "DISTANCE": distance,
                "DEP_HOUR": hour,
                "MONTH": month,
                "DAY_OF_WEEK": day
            }])

            prediction = model.predict(flight)[0]

            probabilities = model.predict_proba(flight)[0]

            delay_index = list(
                model.classes_
            ).index(1)

            delay_probability = (
                probabilities[delay_index] * 100
            )

            st.subheader("Prediction Result")

            if prediction == 1:

                st.error(
                    "✈️ Flight is likely to be DELAYED"
                )

            else:

                st.success(
                    "✈️ Flight is likely to be ON TIME"
                )

            st.metric(
                "Estimated Delay Probability",
                f"{delay_probability:.2f}%"
            )

            st.progress(
                float(delay_probability / 100)
            )

            st.caption(
                "Prediction is based on historical data "
                "and is not a guarantee of actual flight status."
            )

# ---------------------------------
# FOOTER
# ---------------------------------

st.sidebar.divider()

st.sidebar.caption(
    "Flight Delay Prediction Project"
)

st.sidebar.caption(
    "Developed using Python and Machine Learning"
)
