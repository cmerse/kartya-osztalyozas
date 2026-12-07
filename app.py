import pandas as pd
import streamlit as st

from pipeline import SERIES_TYPES, SPLIT_YEAR, load_data, make_features, train_and_evaluate

st.set_page_config(page_title="Kártyás tranzakciók – iparág-osztályozás", layout="wide")


@st.cache_data
def get_data():
    return load_data()


@st.cache_resource(show_spinner="Modell betanítása...")
def get_model():
    return train_and_evaluate(get_data())


d = get_data()
model, report, cm, labels = get_model()

st.title("Elektronikus kártyás tranzakciók – iparág-osztályozás")
st.caption("Forrás: Stats NZ, 2000.01–2025.03. Célváltozó: iparági csoport (8 osztály).")

tab_predict, tab_eval, tab_data = st.tabs(["Predikció", "Modell értékelése", "Adatok"])

# ---------- 1. Predikció ----------
with tab_predict:
    st.subheader("Melyik iparághoz tartozik az érték?")
    c1, c2 = st.columns(2)
    with c1:
        year = st.slider("Év", 2000, 2025, 2024)
        month = st.slider("Hónap", 1, 12, 3)
    with c2:
        value_m = st.number_input("Érték (millió NZD)", min_value=0.1, value=500.0, step=10.0)
        series_type = st.selectbox("Idősor típusa", SERIES_TYPES)

    X_new = make_features(year, month, value_m * 1_000_000, series_type)
    proba = pd.Series(model.predict_proba(X_new)[0], index=model.classes_).sort_values(ascending=False)

    st.metric("Legvalószínűbb iparág", proba.index[0], f"{proba.iloc[0]:.0%}")
    st.bar_chart(proba)

# ---------- 2. Értékelés ----------
with tab_eval:
    st.subheader(f"Teszthalmaz: {SPLIT_YEAR}-től (időbeli szétválasztás)")
    st.dataframe(report, width="stretch")
    st.markdown("**Konfúziós mátrix**")
    st.dataframe(cm, width="stretch")
    st.info(
        "A modell csak az időpontból, az érték nagyságrendjéből és az idősor típusából "
        "tippel, ezért néhány iparágat (pl. Non-retail, Services) nehezen különít el."
    )

# ---------- 3. Adatok ----------
with tab_data:
    industry = st.multiselect("Iparág", labels, default=labels[:3])
    chart = (
        d[(d.Series_title_1 == "Actual") & d.Series_title_2.isin(industry)]
        .assign(date=lambda x: pd.to_datetime(dict(year=x.year, month=x.month, day=1)))
        .pivot_table(index="date", columns="Series_title_2", values="value")
    )
    st.line_chart(chart)
    st.dataframe(d.head(200), width="stretch")
