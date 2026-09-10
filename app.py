import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
import streamlit as st
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Insurance Charge Estimator", layout="centered")

# Relative path: works both locally and on Streamlit Cloud
DATA_PATH = Path(__file__).parent / "insurance.csv"


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def train_model(df):
    df_model = df.copy()
    df_model["sex"] = df_model["sex"].map({"male": 1, "female": 0})
    df_model["smoker"] = df_model["smoker"].map({"yes": 1, "no": 0})
    df_model = df_model.drop(columns=["region"])

    X = df_model.drop(columns=["charges"])
    y = df_model["charges"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=40
    )
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, list(X_train.columns), y_test, y_pred


df = load_data()
model, feature_cols, y_test, y_pred = train_model(df)

st.title("Insurance charge estimator")
st.write(
    f"A linear regression model trained on {len(df):,} insurance records. "
    "Enter a profile to estimate annual medical charges."
)

tab_predict, tab_model, tab_data = st.tabs(["Estimate", "Model performance", "Explore data"])

# ---------- Prediction ----------
with tab_predict:
    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", 18, 64, 35)
        bmi = st.number_input("BMI", min_value=15.0, max_value=55.0, value=27.5, step=0.1)
        children = st.number_input("Children", min_value=0, max_value=5, value=0, step=1)
    with col2:
        sex = st.radio("Sex", ["male", "female"], horizontal=True)
        smoker = st.radio("Smoker", ["no", "yes"], horizontal=True)

    sample = pd.DataFrame([{
        "age": age,
        "sex": 1 if sex == "male" else 0,
        "bmi": bmi,
        "children": children,
        "smoker": 1 if smoker == "yes" else 0,
    }])[feature_cols]

    pred = model.predict(sample)[0]
    st.metric("Estimated annual charges", f"${max(pred, 0):,.0f}")
    if pred < 0:
        st.caption("The raw model output was negative, a known limit of linear regression at the low end. Shown as $0.")

# ---------- Model performance ----------
with tab_model:
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    c1, c2 = st.columns(2)
    c1.metric("R² on test set", f"{r2_score(y_test, y_pred):.3f}")
    c2.metric("RMSE", f"${rmse:,.0f}")

    st.subheader("Coefficients")
    coef = pd.DataFrame({"feature": feature_cols, "coefficient": model.coef_})
    st.dataframe(coef.style.format({"coefficient": "{:,.2f}"}), hide_index=True)
    st.caption(f"Intercept: {model.intercept_:,.2f}")

    residuals = y_test - y_pred

    st.subheader("Residual distribution")
    fig, ax = plt.subplots()
    sb.kdeplot(residuals, fill=True, ax=ax)
    ax.set_xlabel("residual")
    st.pyplot(fig)

    st.subheader("Residuals vs predicted")
    fig, ax = plt.subplots()
    ax.scatter(y_pred, residuals, alpha=0.5)
    ax.axhline(0, color="gray", linestyle="--")
    ax.set_xlabel("predicted charges")
    ax.set_ylabel("residual")
    st.pyplot(fig)

# ---------- EDA ----------
with tab_data:
    feature = st.selectbox("Compare charges by", ["smoker", "sex", "region"])
    fig, ax = plt.subplots()
    sb.boxplot(data=df, x=feature, y="charges", showmeans=True, ax=ax)
    st.pyplot(fig)
    st.dataframe(df.head(20), hide_index=True)
