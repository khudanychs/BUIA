# Predikce deště v Austrálii – přehled řešení a výsledků

**Úloha:** Binární klasifikace (`RainTomorrow`: `0 = Neprší`, `1 = Prší`)  
**Dataset:** [Rain in Australia (`weatherAUS.csv`)](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)  
**Zdrojový kód:** [main.py](main.py)

---

## 1. Analýza datasetu

* **Rozsah:** 145 460 záznamů, 23 sloupců (16 číselných, 6 textových + cíl `RainTomorrow`).
* **Nevyváženost tříd (po odstranění 3 267 řádků bez cíle → 142 193 řádků):**
  * `Neprší (0)`: **77,58 %** (110 316)
  * `Prší (1)`: **22,42 %** (31 877) → poměr cca **3,5 : 1**
* **Chybějící hodnoty (`NaN`):** `Sunshine` (48,0 %), `Evaporation` (43,2 %), `Cloud3pm` (40,8 %), `Cloud9am` (38,4 %), `Pressure` (~10,3 %).
  * Prosté `.dropna()` by odstranilo přes 60 % datasetu → nutné doplňování hodnot (*imputace*).
* **Kategorické atributy:** `Location` (49 měst), směry větru (3 × 16 stran), `RainToday` (2 hodnoty) a `Date` (3 436 dnů → převedeno na `Month` 1–12 pro zachycení sezónnosti).

---

## 2. Architektura `Pipeline` a rozdělení dat

* **Train / Test split:** 80 / 20 (**113 754** / **28 439** řádků), stratifikovaný (`stratify=y`, `random_state=42`) → zachovává přesný poměr tříd.
* **Ochrana proti *data leakage*:** veškeré mediány, škály i slovníky kategorií se počítají výhradně z trénovací sady uvnitř `Pipeline` (`fit_transform` na train, pouze `transform` na test).

```text
                ┌── 17 číselných ──▶ SimpleImputer(median)        ──▶ StandardScaler ──┐
Surová data ────┤                                                                      ├──▶ Klasifikátor ──▶ 0 / 1
                └──  5 textových ──▶ SimpleImputer(most_frequent) ──▶ OneHotEncoder  ──┘
```

---

## 3. Srovnávané modely

| Model | Princip rozhodování | Silná stránka | Omezení |
| :--- | :--- | :--- | :--- |
| **Logistická regrese** | Lineární vážený součet převedený **sigmoidou** na pravděpodobnost (0, 1); minimalizuje křížovou entropii. | Velmi rychlá (~0,5 s), jednoduchá interpretace. | Pouze lineární hranice; vyžaduje škálování (`StandardScaler`). |
| **Random Forest** | Soubor **100 rozhodovacích stromů** (bootstrapping řádků + náhodný výběr sloupců) a většinové hlasování. | Zachycuje nelineární kombinace atributů; vyšší F1. | ~10× pomalejší trénování; nutná regularizace (`max_depth=16`, `min_samples_leaf=5`). |

---

## 4. Výběr metrik kvality

* **Správnost (`Accuracy`) nestačí:** triviální model tipující vždy `Neprší` má **77,58 %**, ale nulovou hodnotu.
* **Pokrytí (`Recall`) – klíčová metrika pro déšť:** podíl skutečně deštivých dnů, které model včas zachytil (minimalizuje přehlédnutý déšť `FN`).
* **Přesnost (`Precision`):** spolehlivost hlášení deště (hlídá falešné poplachy `FP`).
* **F-míra (`F1-score`):** harmonický průměr `Precision` a `Recall` – hlavní kritérium pro výběr modelu.

---

## 5. Naměřené výsledky (testovací sada: 28 439 dnů)

| Model | Accuracy | Precision (Prší) | Recall (Prší) | F1 (Prší) | Přehlédnuto (`FN`) | Čas |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistická regrese (výchozí)** | 0,8494 | 0,7340 | 0,5144 | 0,6049 | 3 096 | **0,47 s** |
| **Logistická regrese (`balanced`)** | 0,7942 | 0,5279 | **0,7765** | 0,6285 | **1 425** | 0,50 s |
| **Random Forest (výchozí)** | **0,8509** | **0,7937** | 0,4527 | 0,5766 | 3 489 | 4,48 s |
| **Random Forest (`balanced`)** | 0,8111 | 0,5569 | 0,7688 | **0,6459** | 1 474 | 4,71 s |

---

## 6. Nejdůležitější atributy (`feature_importances_` – RF)

1. **`Humidity3pm`** (odpolední vlhkost) – **21,55 %**
2. **`Sunshine`** (sluneční svit) – **8,80 %**
3. **`Cloud3pm`** (odpolední oblačnost) – **6,54 %**
4. **`Rainfall`** (dnešní srážky) – **6,17 %**
5. **`Pressure3pm`** (odpolední tlak) – **6,00 %**

*Pozorování: odpolední měření (`3pm`) mají konzistentně vyšší váhu než ranní (`9am`), protože jsou časově blíže následujícímu dni.*

---

## 7. Závěr

* **Nevyváženost tříd je zásadní:** výchozí modely mají ~85 % správnost, ale přehlédnou přibližně polovinu dešťů (`Recall` 45–51 %). Parametr `class_weight="balanced"` sníží `FN` na méně než polovinu a zvedne `Recall` k ~77 %.
* **Doporučený model:** **Random Forest (`balanced`)** dosahuje nejvyšší **F-míry (`0,6459`)** a je uložen jako kompletní `Pipeline` (`model_pocasi.joblib`). Pro scénáře vyžadující rychlý trénink je silnou alternativou vyvážená Logistická regrese (`0,5 s`, `F1 = 0,6285`).
* **Další možný krok:** chronologické rozdělení dat (podle roků) pro reálné časové nasazení a otestování gradient boostingu (`HistGradientBoostingClassifier`).
