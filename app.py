# app.py
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from streamlit_option_menu import option_menu

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

# -------------------
# CONFIG
# -------------------
st.set_page_config(page_title="Employee Layout Prediction", layout="wide")

# -------------------
# SIDEBAR NAVIGATION
# -------------------
with st.sidebar:
    selected = option_menu(
        menu_title="📊 Employee Layout App",
        options=["Home", "EDA", "Model Training", "Predictions", "Dashboard"],
        icons=["house", "bar-chart", "cpu", "person-check", "people"],
        menu_icon="cast",
        default_index=0,
    )

    # Dark/Light theme toggle (minimal CSS injection)
    theme_choice = st.radio("🎨 Theme", ["Light", "Dark"], horizontal=True)
    if theme_choice == "Dark":
        st.markdown(
            """
            <style>
            body { background-color: #0e1117; color: #fafafa; }
            .stApp { background-color: #0e1117; }
            .stMarkdown, .stDataFrame, .stPlotlyChart {
                background-color: #1e2229;
                border-radius: 10px;
                padding: 10px;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

# -------------------
# GLOBALS
# -------------------
MODEL_PATH = "employee_model.pkl"


# -------------------
# FUNCTIONS
# -------------------
def preprocess_data(df):
    """Preprocess employee dataset."""
    df = df.copy()
    df = df.fillna(method="ffill")  # Fill missing
    le = LabelEncoder()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = le.fit_transform(df[col].astype(str))
    return df


def train_model(df, target_col="performance_rating"):
    """Train and save ML model."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    # Save
    joblib.dump((model, scaler, list(X.columns)), MODEL_PATH)

    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted"),
        "recall": recall_score(y_test, y_pred, average="weighted"),
        "f1": f1_score(y_test, y_pred, average="weighted"),
        "conf_matrix": confusion_matrix(y_test, y_pred),
    }


def load_model():
    return joblib.load(MODEL_PATH)


def predict_employee(input_data):
    model, scaler, feature_cols = load_model()
    input_scaled = scaler.transform([input_data])
    return model.predict(input_scaled)[0]


# -------------------
# PAGES
# -------------------
if selected == "Home":
    st.title("📊 Employee Performance Layout Prediction & HR Analytics Dashboard")
    st.write("Welcome to the Employee Layout Prediction Web App!")
    st.markdown(
        """
        ### Features:
        - Upload employee dataset  
        - Explore data with interactive visualizations  
        - Train ML model (RandomForest)  
        - Predict employee performance layout (High/Medium/Low)  
        - Interactive HR dashboard with what-if analysis  
        """
    )

# -------------------
# EDA
# -------------------
elif selected == "EDA":
    st.title("🔍 Exploratory Data Analysis")

    file = st.file_uploader("Upload Employee Dataset (CSV)", type="csv")

    if file:
        uploaded_df = pd.read_csv(file)
        st.session_state["uploaded_df"] = uploaded_df  # ✅ Save dataset
        st.success("Dataset uploaded successfully!")
        st.dataframe(uploaded_df.head())

        # Example plots
        if "performance_rating" in uploaded_df.columns:
            fig = px.histogram(
                uploaded_df, x="performance_rating", title="Performance Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)

        if "department" in uploaded_df.columns:
            dept_count = uploaded_df["department"].value_counts().reset_index()
            fig = px.bar(
                dept_count,
                x="index",
                y="department",
                title="Employees per Department",
            )
            st.plotly_chart(fig, use_container_width=True)

# -------------------
# MODEL TRAINING
# -------------------
elif selected == "Model Training":
    st.title("⚙️ Train Model")

    if "uploaded_df" in st.session_state:
        uploaded_df = st.session_state["uploaded_df"]
        df = preprocess_data(uploaded_df)

        # Ask user to select target column
        target_col = st.selectbox(
            "Select the target column for prediction",
            options=df.columns,
            index=list(df.columns).index("performance_rating") if "performance_rating" in df.columns else 0
        )

        if target_col:
            metrics = train_model(df, target_col=target_col)
            st.success(f"Model trained on **{target_col}** and saved successfully!")

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Accuracy", f"{metrics['accuracy']:.2f}")
            col2.metric("Precision", f"{metrics['precision']:.2f}")
            col3.metric("Recall", f"{metrics['recall']:.2f}")
            col4.metric("F1 Score", f"{metrics['f1']:.2f}")

            st.write("Confusion Matrix:")
            st.write(metrics["conf_matrix"])
        else:
            st.error("Please select a target column.")
    else:
        st.warning("Upload dataset in EDA section first.")


# -------------------
# PREDICTIONS
# -------------------
# -------------------
# PREDICTIONS
# -------------------
elif selected == "Predictions":
    st.title("🎯 Predict Employee Performance Layout")

    # Check if dataset uploaded
    if "uploaded_df" not in st.session_state:
        st.warning("Upload dataset in EDA section first.")
    else:
        uploaded_df = st.session_state["uploaded_df"]

        # Check if model exists in session or on disk
        model_ready = st.session_state.get("model_trained", False)
        if not model_ready:
            import os
            model_ready = os.path.exists(MODEL_PATH)
            st.session_state["model_trained"] = model_ready  # sync session flag

        if model_ready:
            # Load model
            model, scaler, feature_cols = load_model()
            df = preprocess_data(uploaded_df)

            # Take inputs
            st.subheader("Enter Employee Details")
            inputs = []
            for col in feature_cols:
                # Use first row as default
                val = st.number_input(f"{col}", value=float(df[col].iloc[0]))
                inputs.append(val)

            if st.button("Predict"):
                try:
                    prediction = predict_employee(inputs)
                    st.success(f"Predicted Employee Layout: {prediction}")
                except Exception as e:
                    st.error(f"Error in prediction: {e}")
        else:
            st.warning("Train the model before making predictions.")


# -------------------
# DASHBOARD
# -------------------

# -------------------
# DASHBOARD
# -------------------
# -------------------
# DASHBOARD
# -------------------
# -------------------
# DASHBOARD
# -------------------
elif selected == "Dashboard":
    st.title("📋 Employee Dashboard")

    if "uploaded_df" in st.session_state:
        uploaded_df = st.session_state["uploaded_df"]

        # Detect employee ID column
        possible_id_cols = ["EmpID", "employee_id", "Employee_ID", "ID", "emp_id"]
        emp_col = next((col for col in possible_id_cols if col in uploaded_df.columns), None)

        if not emp_col:
            st.warning(f"Dataset does not contain an employee ID column. Checked: {possible_id_cols}")
        else:
            uploaded_df[emp_col] = uploaded_df[emp_col].astype(str).str.strip()

            # Input employee ID
            emp_id = st.text_input("Enter Employee ID").strip()

            if emp_id:
                record = uploaded_df[uploaded_df[emp_col] == emp_id]
                if not record.empty:
                    st.subheader("Employee Record")
                    st.dataframe(record)

                    # Predict if model exists
                    if os.path.exists(MODEL_PATH):
                        df = preprocess_data(uploaded_df)
                        model, scaler, feature_cols = load_model()
                        input_data = df.loc[uploaded_df[emp_col] == emp_id, feature_cols].iloc[0].values
                        pred = predict_employee(input_data)
                        st.success(f"Predicted Layout: {pred}")
                else:
                    st.warning("Employee ID not found.")

            st.markdown("---")
            st.subheader("📊 Dashboard Charts")

            # 1. Gender distribution
            if "Gender" in uploaded_df.columns:
                gender_count = uploaded_df["Gender"].value_counts().reset_index()
                gender_count.columns = ["Gender", "Count"]
                fig1 = px.pie(gender_count, names="Gender", values="Count", title="Gender Distribution")
                st.plotly_chart(fig1, use_container_width=True)

            # 2. Department-wise employee count
            if "Dept" in uploaded_df.columns:
                dept_count = uploaded_df["Dept"].value_counts().reset_index()
                dept_count.columns = ["Department", "Count"]
                fig2 = px.bar(dept_count, x="Department", y="Count", title="Employees per Department")
                st.plotly_chart(fig2, use_container_width=True)

            # 3. Job Level distribution
            if "JobLevel" in uploaded_df.columns:
                fig3 = px.histogram(uploaded_df, x="JobLevel", nbins=5, title="Job Level Distribution")
                st.plotly_chart(fig3, use_container_width=True)

            # 4. Average Workload and Stress by Department
            if "Dept" in uploaded_df.columns:
                metrics = ["Workload", "Stress"]
                for metric in metrics:
                    if metric in uploaded_df.columns:
                        avg_metric = uploaded_df.groupby("Dept")[metric].mean().reset_index()
                        avg_metric.columns = ["Department", f"Avg_{metric}"]
                        fig = px.bar(avg_metric, x="Department", y=f"Avg_{metric}", title=f"Average {metric} by Department")
                        st.plotly_chart(fig, use_container_width=True)

            # 5. Experience distribution
            if "Experience" in uploaded_df.columns:
                fig4 = px.histogram(uploaded_df, x="Experience", nbins=10, title="Experience Distribution (Years)")
                st.plotly_chart(fig4, use_container_width=True)

            # 6. Job Satisfaction distribution
            if "JobSatisfaction" in uploaded_df.columns:
                fig5 = px.histogram(uploaded_df, x="JobSatisfaction", nbins=5, title="Job Satisfaction Distribution")
                st.plotly_chart(fig5, use_container_width=True)

            # 7. Team Size distribution
            if "TeamSize" in uploaded_df.columns:
                fig6 = px.histogram(uploaded_df, x="TeamSize", nbins=10, title="Team Size Distribution")
                st.plotly_chart(fig6, use_container_width=True)
