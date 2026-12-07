"""Adatelőkészítés és modell: iparág-osztályozás az NZ kártyás tranzakciós adaton."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

DATA_PATH = "data/transactions.csv"
TARGET = "Series_title_2"          # iparág
SERIES_TYPES = ["Actual", "Seasonally adjusted", "Trend"]
SPLIT_YEAR = 2022                  # 2022-től kezdve a teszthalmaz


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Csak az iparági csoport, dollárban, hiányzó érték nélkül
    d = df[df.Group.str.startswith("Values") & (df.UNITS == "Dollars")]
    d = d.dropna(subset=["Data_value"]).copy()
    d["value"] = d.Data_value * 10 ** d.Magnitude  # a Magnitude miatt kell
    d["year"] = d.Period.astype(int)
    d["month"] = ((d.Period - d.year) * 100).round().astype(int)
    return d


def make_features(year, month, value, series_type) -> pd.DataFrame:
    """Jellemzők előállítása. Egyetlen sorra és egész DataFrame-re is működik."""
    X = pd.DataFrame(
        {
            "year": np.atleast_1d(year),
            "month": np.atleast_1d(month),
            "log_value": np.log10(np.clip(np.atleast_1d(value), 1, None)),
            "series_type": np.atleast_1d(series_type),
        }
    )
    for s in SERIES_TYPES:                      # fix oszlopsorrend
        X[f"Series_title_1_{s}"] = (X.series_type == s).astype(int)
    return X.drop(columns="series_type")


def build_xy(d: pd.DataFrame):
    X = make_features(d.year.values, d.month.values, d.value.values, d.Series_title_1.values)
    return X, d[TARGET].reset_index(drop=True)


def train_and_evaluate(d: pd.DataFrame):
    """Visszaad: végső modell (minden adaton), riport, konfúziós mátrix, osztálynevek."""
    X, y = build_xy(d)
    train = (d.year < SPLIT_YEAR).values
    test = ~train

    eval_model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
    ).fit(X[train], y[train])
    pred = eval_model.predict(X[test])

    report = pd.DataFrame(
        classification_report(y[test], pred, output_dict=True, zero_division=0)
    ).T.round(2)
    labels = sorted(y.unique())
    cm = pd.DataFrame(
        confusion_matrix(y[test], pred, labels=labels),
        index=[f"valós: {l}" for l in labels],
        columns=[f"jósolt: {l}" for l in labels],
    )

    final_model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
    ).fit(X, y)
    return final_model, report, cm, labels


if __name__ == "__main__":
    d = load_data()
    _, report, cm, _ = train_and_evaluate(d)
    print(report)
    print(cm)
