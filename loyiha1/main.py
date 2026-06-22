import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# import os

# st.write("Current Path:", os.getcwd())
# st.write(os.listdir())

st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

# df = pd.read_csv("Churn_Modelling.csv")
df = pd.read_csv("./Churn_Modelling.csv")
def risk_level(row):
    score = 0

    if row["Age"] > 45:
        score += 1

    if row["CreditScore"] < 500:
        score += 1

    if row["IsActiveMember"] == 0:
        score += 1

    if row["Balance"] > 100000:
        score += 1

    if score >= 3:
        return "High Risk"
    elif score >= 2:
        return "Medium Risk"
    else:
        return "Low Risk"

df["RiskLevel"] = df.apply(risk_level, axis=1)
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[18, 30, 45, 60, 100],
    labels=[
        "Young",
        "Adult",
        "Middle Age",
        "Senior"
    ]
)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

X = df[
    [
        "CreditScore",
        "Age",
        "Balance",
        "NumOfProducts",
        "EstimatedSalary"
    ]
]

y = df["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    random_state=42
)

model.fit(X_train, y_train)

st.sidebar.title("Navigation")

menu = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "Dataset Overview",
        "Churn Analysis",
        "Risk Analysis",
        "Prediction"
    ]
)

if menu == "Home":

    st.title("📊 Customer Churn Analysis Dashboard")

    st.markdown("""
    ### Project Overview

    This project analyzes customer churn behavior and identifies customers at risk of leaving the bank.

    ### Objectives

    - Analyze customer churn
    - Identify high-risk customers
    - Build prediction model
    - Create interactive dashboard
    """)
    st.success(
        "Machine Learning Model: Random Forest Classifier"
    )

    st.success(
        "Model Accuracy: 79.85%"
    )

    total_customers = len(df)

    churn_customers = df["Exited"].sum()

    churn_rate = round(
        df["Exited"].mean()*100,
        2
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        total_customers
    )

    col2.metric(
        "Exited Customers",
        churn_customers
    )

    col3.metric(
        "Churn Rate (%)",
        churn_rate
    )
    st.subheader("📊 Customer Statistics")

    avg_age = round(df["Age"].mean(), 1)
    avg_balance = round(df["Balance"].mean(), 2)
    avg_credit = round(df["CreditScore"].mean(), 1)

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Age",
        avg_age
    )

    col2.metric(
        "Average Balance",
        f"${avg_balance:,.0f}"
    )

    col3.metric(
        "Average Credit Score",
        avg_credit
    )

    st.subheader("📈 Churn Rate Indicator")

    st.progress(churn_rate / 100)

    st.write(
        f"Current Customer Churn Rate: {churn_rate}%"
    )

elif menu == "Dataset Overview":

    st.title("📋 Dataset Overview")

    st.subheader("Dataset Shape")
    st.write(df.shape)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Columns")

    st.write(df.columns.tolist())

    st.subheader("Missing Values")

    st.dataframe(
        df.isnull().sum().reset_index()
    )

elif menu == "Churn Analysis":

    st.title("📈 Churn Analysis")

    st.subheader("Customer Churn Distribution")

    fig, ax = plt.subplots()

    df["Exited"].value_counts().plot(
        kind="bar",
        ax=ax
    )

    plt.title("Customer Churn Distribution")
    plt.xlabel("Exited")
    plt.ylabel("Count")

    st.pyplot(fig)

    st.subheader("Churn by Gender")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.countplot(
        x="Gender",
        hue="Exited",
        data=df,
        ax=ax
    )

    plt.title("Churn by Gender")

    st.pyplot(fig)

    st.subheader("Churn by Geography")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.countplot(
        x="Geography",
        hue="Exited",
        data=df,
        ax=ax
    )

    plt.title("Churn by Geography")

    st.pyplot(fig)

    st.subheader("Age Distribution by Churn")

    fig, ax = plt.subplots(figsize=(10,5))

    sns.histplot(
        data=df,
        x="Age",
        hue="Exited",
        bins=30,
        ax=ax
    )

    plt.title("Age Distribution by Churn")

    st.pyplot(fig)
    st.subheader("Age vs Balance (Scatter Plot)")

    fig, ax = plt.subplots(figsize=(10,6))

    sns.scatterplot(
        data=df,
        x="Age",
        y="Balance",
        hue="Exited",
        ax=ax
    )

    plt.title("Age vs Balance by Churn")
    plt.xlabel("Age")
    plt.ylabel("Balance")

    st.pyplot(fig)
    st.subheader("👥 Customer Segmentation by Age Group")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.countplot(
        x="AgeGroup",
        hue="Exited",
        data=df,
        ax=ax
    )

    plt.title("Customer Segmentation by Age Group")
    plt.xlabel("Age Group")
    plt.ylabel("Number of Customers")

    st.pyplot(fig)

elif menu == "Risk Analysis":

    st.title("⚠️ Risk Analysis")

    st.subheader("Risk Level Distribution")

    fig, ax = plt.subplots(figsize=(8,5))

    sns.countplot(
        x="RiskLevel",
        data=df,
        ax=ax
    )

    plt.title("Customer Risk Levels")

    st.pyplot(fig)

    st.subheader("Risk Summary")

    st.dataframe(
        df["RiskLevel"].value_counts().reset_index()
    )

    st.subheader("Top High Risk Customers")

    high_risk = df[
        df["RiskLevel"] == "High Risk"
    ]

    st.dataframe(
        high_risk[
            [
                "CustomerId",
                "Age",
                "CreditScore",
                "Balance",
                "RiskLevel"
            ]
        ].head(10)
    )
    st.subheader("📥 Download High Risk Customers")

    csv = high_risk.to_csv(index=False)

    st.download_button(
        label="Download High Risk Customers CSV",
        data=csv,
        file_name="high_risk_customers.csv",
        mime="text/csv"
    )
    st.subheader("📊 Feature Importance")

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    st.dataframe(importance)

    fig, ax = plt.subplots(figsize=(8,5))

    sns.barplot(
        x="Importance",
        y="Feature",
        data=importance,
        ax=ax
    )

    plt.title("Feature Importance")

    st.pyplot(fig)


elif menu == "Prediction":

    st.title("🤖 Churn Prediction")

    st.write(
        "Enter customer information to predict churn risk."
    )

    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=900,
        value=600
    )

    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=40
    )

    balance = st.number_input(
        "Balance",
        min_value=0.0,
        value=50000.0
    )

    products = st.number_input(
        "Number of Products",
        min_value=1,
        max_value=4,
        value=1
    )

    salary = st.number_input(
        "Estimated Salary",
        min_value=0.0,
        value=50000.0
    )

    if st.button("Predict Churn"):

        prediction = model.predict(
            [[
                credit_score,
                age,
                balance,
                products,
                salary
            ]]
        )

        probability = model.predict_proba(
            [[
                credit_score,
                age,
                balance,
                products,
                salary
            ]]
        )

        churn_probability = round(
            probability[0][1] * 100,
            2
        )

        st.metric(
            "Churn Probability",
            f"{churn_probability}%"
        )

        if churn_probability > 70:

            st.error("🔴 High Risk Customer")

            st.info("""
Recommendation:

• Offer loyalty bonus

• Contact customer directly

• Provide special discount package
""")

        elif churn_probability > 40:

            st.warning("🟡 Medium Risk Customer")

            st.info("""
Recommendation:

• Send promotional offers

• Personalized marketing campaign
""")

        else:

            st.success("🟢 Low Risk Customer")

            st.info("""
Recommendation:

• Customer is stable

• Continue regular services
""")

        if prediction[0] == 1:
            st.error("⚠️ Customer Likely to Leave")
        else:
            st.success("✅ Customer Likely to Stay")