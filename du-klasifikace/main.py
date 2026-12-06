from pathlib import Path
import pickle
import time
import joblib
import kagglehub
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_weather_data() -> pd.DataFrame:
    """Stáhne (nebo načte z lokální cache) dataset Rain in Australia."""
    # Pevná verze /versions/2 umožní okamžité načtení z cache i offline
    dataset_dir = Path(
        kagglehub.dataset_download("jsphyg/weather-dataset-rattle-package/versions/2")
    )
    return pd.read_csv(dataset_dir / "weatherAUS.csv")


def analyze_dataset(df: pd.DataFrame) -> None:
    """Provede základní explorativní analýzu (EDA): atributy, chybějící hodnoty a třídy."""
    print("================ 1. ANALÝZA DATASETU ================")
    print(f"Celkový rozměr: {df.shape[0]} řádků, {df.shape[1]} sloupců\n")

    # Zastoupení cílových tříd včetně chybějících hodnot (NaN)
    counts = df["RainTomorrow"].value_counts(dropna=False)
    ratios = (df["RainTomorrow"].value_counts(normalize=True, dropna=False) * 100).round(2)
    print("Rozložení cílového atributu RainTomorrow (před čištěním):")
    print(pd.DataFrame({"počet": counts, "podíl (%)": ratios}))

    # Rozdělení vstupních atributů na číselné a textové (kategorické)
    input_df = df.drop(columns=["RainTomorrow"])
    num_cols = input_df.select_dtypes(include="number").columns.tolist()
    cat_cols = input_df.select_dtypes(exclude="number").columns.tolist()

    print(f"\nČíselné vstupní atributy ({len(num_cols)}): {', '.join(num_cols)}")
    print(f"Kategorické / textové atributy ({len(cat_cols)}):")
    for col in cat_cols:
        # nunique() spočítá počet unikátních hodnot v daném sloupci (bez NaN)
        print(f"  - {col:14s}: {input_df[col].nunique():4d} unikátních hodnot")

    # Top sloupce s největším podílem chybějících hodnot
    missing_pct = (df.isna().mean() * 100).sort_values(ascending=False).round(1)
    print("\nChybějící hodnoty (%) – sloupce nad 5 %:")
    print(missing_pct[missing_pct >= 5.0])


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Vytvoří předzpracování zvlášť pro číselné a textové sloupce.

    Vše běží uvnitř Pipeline -> mediány a škály se spočítají VÝHRADNĚ z trénovacích dat
    (zabrání tzv. data leakage z testovací sady).
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )


def evaluate_model(
    name: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict:
    """Natrénuje pipeline, změří čas a vrátí slovník naměřených metrik pro souhrnnou tabulku."""
    # time.perf_counter() je přesné měření reálného času (jako std::time::Instant::now() v Rustu)
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    print(f"\n================ {name} ================")
    print(f"Čas trénování: {train_seconds:.2f} s | Správnost (Accuracy): {acc:.4f}")
    print("Matice záměn (Confusion Matrix):")
    print(f"  TN (správně Neprší): {cm[0, 0]:6d} | FP (falešný déšť):  {cm[0, 1]:6d}")
    print(f"  FN (přehlédnutý):    {cm[1, 0]:6d} | TP (správně Prší):  {cm[1, 1]:6d}")
    print("\nDetailní report (Přesnost / Pokrytí / F-míra):")
    print(classification_report(y_test, y_pred, target_names=["Neprší (0)", "Prší (1)"]))

    return {
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision (Prší)": round(prec, 4),
        "Recall (Prší)": round(rec, 4),
        "F1 (Prší)": round(f1, 4),
        "FN (přehlédnuto)": int(cm[1, 0]),
        "Čas (s)": round(train_seconds, 2),
    }


def print_top_features(rf_pipeline: Pipeline, top_n: int = 8) -> None:
    """Vypíše nejdůležitější atributy, podle kterých se Random Forest nejvíce rozhoduje.

    Důležitost (feature_importances_) měří, o kolik průměrně daný atribut snížil
    Gini impurity (chaos) napříč všemi 100 stromy v lese. Součet všech důležitostí je 1.0 (100 %).
    """
    # Vytáhneme názvy sloupců po OneHotEncodingu přímo z kroku "prep" a váhy z kroku "model"
    feature_names = rf_pipeline.named_steps["prep"].get_feature_names_out()
    importances = rf_pipeline.named_steps["model"].feature_importances_

    # Spárujeme název s váhou, seřadíme sestupně a vezmeme prvních `top_n`
    top = sorted(zip(feature_names, importances), key=lambda item: item[1], reverse=True)[:top_n]

    print(f"\n================ TOP {top_n} NEJDŮLEŽITĚJŠÍCH ATRIBUTŮ (RF) ================")
    for rank, (name, imp) in enumerate(top, start=1):
        # Odstraníme prefix "num__" / "cat__", který přidává ColumnTransformer
        clean_name = name.split("__", maxsplit=1)[-1]
        print(f"  {rank}. {clean_name:20s}: {imp * 100:5.2f} %")


def main() -> None:
    df = load_weather_data()

    # 1. Explorativní analýza surového datasetu
    analyze_dataset(df)

    # 2. Čištění cíle a úprava data (Date -> Month 1..12)
    df = df.dropna(subset=["RainTomorrow"]).copy()
    df["Month"] = pd.to_datetime(df["Date"]).dt.month
    df = df.drop(columns=["Date"])

    # 3. Příprava X (vstupy) a y (cíl: No -> 0, Yes -> 1)
    X = df.drop(columns=["RainTomorrow"])
    y = df["RainTomorrow"].map({"No": 0, "Yes": 1})

    # 4. Stratifikované rozdělení 80 / 20 (zachová poměr 77.6 % / 22.4 % v obou sadách)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nPo vyčištění cíle: {len(df)} řádků -> train: {len(X_train)}, test: {len(X_test)}")

    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

    # 5. Definice a srovnání 4 konfigurací (2 algoritmy × výchozí vs. balanced váhy)
    experiments = [
        (
            "Logistická regrese (výchozí)",
            Pipeline(
                steps=[
                    ("prep", build_preprocessor(numeric_cols, categorical_cols)),
                    ("model", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
        ),
        (
            "Logistická regrese (balanced)",
            Pipeline(
                steps=[
                    ("prep", build_preprocessor(numeric_cols, categorical_cols)),
                    (
                        "model",
                        LogisticRegression(
                            max_iter=1000, class_weight="balanced", random_state=42
                        ),
                    ),
                ]
            ),
        ),
        (
            "Random Forest (výchozí)",
            Pipeline(
                steps=[
                    ("prep", build_preprocessor(numeric_cols, categorical_cols)),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=100,
                            max_depth=16,
                            min_samples_leaf=5,
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
        (
            "Random Forest (balanced)",
            Pipeline(
                steps=[
                    ("prep", build_preprocessor(numeric_cols, categorical_cols)),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=100,
                            max_depth=16,
                            min_samples_leaf=5,
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
    ]

    results = []
    for name, pipeline in experiments:
        metrics_row = evaluate_model(name, pipeline, X_train, X_test, y_train, y_test)
        results.append(metrics_row)

    # 6. Souhrnná srovnávací tabulka všech 4 modelů
    print("\n================ SOUHRNNÉ SROVNÁNÍ MODELŮ ================")
    summary_df = pd.DataFrame(results)
    print(summary_df.to_string(index=False))

    # 7. Analýza důležitosti atributů vítězného modelu (Random Forest balanced)
    best_pipeline = experiments[-1][1]
    print_top_features(best_pipeline, top_n=8)

    # 8. Uložení finální Pipeline (včetně předzpracování) na disk
    out_dir = Path(__file__).resolve().parent
    joblib_path = out_dir / "model_pocasi.joblib"
    pkl_path = out_dir / "model_pocasi.pkl"

    joblib.dump(best_pipeline, joblib_path, compress=3)
    with open(pkl_path, "wb") as f:
        pickle.dump(best_pipeline, f)

    print(f"\nFinální model uložen: {joblib_path.name} a {pkl_path.name}")


if __name__ == "__main__":
    main()
