#Streamlit Cloud → Manage App → Reboot app
#git add .
#git commit -m "Fix dependencies"
#git push origin main
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.impute import SimpleImputer

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="UCL Match Prediction",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ UEFA Champions League Match Prediction")
st.markdown("Machine Learning asosida match natijasini bashorat qilish")

# ---------------- LOAD DATA ----------------
@st.cache_data
def load_data():
    return pd.read_csv("champions_league_matches.csv")

df = load_data()

# ---------------- SIDEBAR ----------------
st.sidebar.title("📊 Navigatsiya")
page = st.sidebar.radio(
    "Bo‘lim tanlang:",
    ["🏠 Dataset", "📈 Grafiklar", "🤖 Model", "🔮 Bashorat"]
)

# ---------------- FEATURES ----------------
features = [
    'date','home_team','away_team','referee',
    'home_possession','away_possession',
    'home_shots_on_target','away_shots_on_target',
    'home_saves','away_saves',
    'home_shots_on_target_pct','away_shots_on_target_pct',
    'home_saves_pct','away_saves_pct'
]

target = df["result"]
X = df[features]
y = target

numeric_features = [
    "home_shots_on_target_pct",
    "away_shots_on_target_pct",
    "home_saves_pct",
    "away_saves_pct"
]

categorical_features = [
    "date","home_team","away_team","referee",
    "home_possession","away_possession",
    "home_shots_on_target","away_shots_on_target",
    "home_saves","away_saves"
]

# ---------------- PREPROCESS ----------------
X = pd.get_dummies(X, columns=categorical_features, drop_first=True)

scaler = StandardScaler()
X[numeric_features] = scaler.fit_transform(X[numeric_features])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

le = LabelEncoder()
y_train = le.fit_transform(y_train)
y_test = le.transform(y_test)

imputer = SimpleImputer(strategy="mean")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# ---------------- MODEL ----------------
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
model.fit(X_train, y_train)

# ---------------- PAGE: DATASET ----------------
if page == "🏠 Dataset":
    st.subheader("📋 Champions League Dataset")
    st.dataframe(df, use_container_width=True)

# ---------------- PAGE: GRAPHICS ----------------
elif page == "📈 Grafiklar":
    st.subheader("📊 Statistik grafiklar (Matplotlib)")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots()
        df["home_shots_on_target"].value_counts().head(10).plot(
            kind="bar", ax=ax
        )
        ax.set_title("Home shots on target")
        ax.set_xlabel("Shots")
        ax.set_ylabel("Count")
        st.pyplot(fig)

    with col2:
        fig, ax = plt.subplots()
        df["result"].value_counts().plot(
            kind="pie", autopct="%1.1f%%", ax=ax
        )
        ax.set_title("Match natijalari")
        st.pyplot(fig)

    # Confusion Matrix
    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds)

    fig, ax = plt.subplots()
    ax.imshow(cm)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center")

    st.pyplot(fig)

# ---------------- PAGE: MODEL ----------------
elif page == "🤖 Model":
    acc = accuracy_score(y_test, model.predict(X_test))
    st.metric("🎯 Random Forest Accuracy", f"{acc:.2f}")

# ---------------- PAGE: PREDICTION ----------------
elif page == "🔮 Bashorat":
    st.subheader("🔮 Match natijasini bashorat qilish")

    home_team = st.selectbox("🏠 Home team", df["home_team"].unique())
    away_team = st.selectbox("✈️ Away team", df["away_team"].unique())

    home_shots_pct = st.slider("Home shots on target %", 0.0, 1.0, 0.5)
    away_shots_pct = st.slider("Away shots on target %", 0.0, 1.0, 0.5)

    home_saves_pct = st.slider("Home saves %", 0.0, 1.0, 0.5)
    away_saves_pct = st.slider("Away saves %", 0.0, 1.0, 0.5)

    if st.button("🔍 Bashorat qilish"):
        input_df = pd.DataFrame([{
            "home_team": home_team,
            "away_team": away_team,
            "home_shots_on_target_pct": home_shots_pct,
            "away_shots_on_target_pct": away_shots_pct,
            "home_saves_pct": home_saves_pct,
            "away_saves_pct": away_saves_pct
        }])

        input_df = pd.get_dummies(input_df)
        input_df = input_df.reindex(columns=X.columns, fill_value=0)
        input_df = imputer.transform(input_df)

        prediction = model.predict(input_df)
        result = le.inverse_transform(prediction)[0]

        st.success(f"🏆 Bashorat qilingan natija: **{result}**")
