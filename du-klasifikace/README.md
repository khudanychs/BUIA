# Klasifikace – predikce deště v Austrálii (`RainTomorrow`)

Řešení klasifikační úlohy nad datasetem [Rain in Australia (`weatherAUS.csv`)](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package) ze slidu 20 kapitoly *Klasifikace*. Cílem je na základě dnešních meteorologických měření určit, zda bude zítra pršet (`Yes` = 1, `No` = 0).

Veškerá níže uvedená čísla a závěry jsou 100% reprodukovatelné spuštěním [main.py](main.py).

---

## 1. Analýza datasetu a vstupních atributů

Surový dataset obsahuje **145 460 řádků** a **23 sloupců** (22 vstupních atributů + 1 cílová třída `RainTomorrow`).

### Zastoupení cílové třídy (`RainTomorrow`)
| Třída | Počet záznamů | Podíl ze surových dat | Podíl po vyčištění `NaN` |
| :--- | :---: | :---: | :---: |
| **`No` (0 – Neprší)** | 110 316 | 75,84 % | **77,58 %** |
| **`Yes` (1 – Prší)** | 31 877 | 21,91 % | **22,42 %** |
| **`NaN` (chybějící cíl)** | 3 267 | 2,25 % | *(odstraněno)* |

*Dataset je výrazně nevyvážený v poměru přibližně **3,5 : 1** ve prospěch dnů bez deště.*

### Přehled vstupních atributů
* **16 číselných atributů:** `MinTemp`, `MaxTemp`, `Rainfall`, `Evaporation`, `Sunshine`, `WindGustSpeed`, `WindSpeed9am`, `WindSpeed3pm`, `Humidity9am`, `Humidity3pm`, `Pressure9am`, `Pressure3pm`, `Cloud9am`, `Cloud3pm`, `Temp9am`, `Temp3pm`.
* **6 kategorických / textových atributů:**
  * `Date` (3 436 unikátních dnů) $\rightarrow$ převedeno na číselný atribut **`Month` (1–12)** pro zachycení roční sezónnosti bez vytváření tisíců zbytečných sloupců.
  * `Location` (49 meteorologických stanic)
  * `WindGustDir`, `WindDir9am`, `WindDir3pm` (každý 16 světových stran)
  * `RainToday` (2 hodnoty: `Yes` / `No`)

### Problém chybějících hodnot (`NaN`)
Některé meteorologické stanice neměří všechny veličiny:
* `Sunshine`: **48,0 %** chybí
* `Evaporation`: **43,2 %** chybí
* `Cloud3pm`: **40,8 %** chybí
* `Cloud9am`: **38,4 %** chybí
* `Pressure9am` / `Pressure3pm`: **~10,3 %** chybí

> **Závěr z analýzy:** Prosté odstranění všech neúplných řádků (`.dropna()`) by zahodilo přes 60 % datasetu. Proto odstraňujeme pouze řádky bez cílové hodnoty `RainTomorrow` (zbývá **142 193 řádků**) a chybějící vstupní hodnoty doplňujeme uvnitř `Pipeline`.

---

## 2. Příprava dat a `Pipeline`

Data jsou rozdělena stratifikovaně (`stratify=y`, `random_state=42`) v poměru **80 / 20**:
* **Trénovací sada:** 113 754 řádků
* **Testovací sada:** 28 439 řádků (22 064 `Neprší`, 6 375 `Prší`)

Předzpracování je zapouzdřeno v `ColumnTransformer` uvnitř `sklearn.pipeline.Pipeline` (veškeré mediány, škály i slovníky kategorií se počítají **výhradně z trénovací sady**, čímž je vyloučen *data leakage*):
1. **Číselné sloupce (`num`):** `SimpleImputer(strategy="median")` $\rightarrow$ `StandardScaler()`.
2. **Kategorické sloupce (`cat`):** `SimpleImputer(strategy="most_frequent")` $\rightarrow$ `OneHotEncoder(handle_unknown="ignore")`.

---

## 3. Zdůvodnění výběru metrik

Protože v datasetu neprší **77,58 %** dnů, je samotná **Správnost (`Accuracy`) zavádějící** – i triviální model, který vždy tipuje `Neprší`, by dosáhl správnosti `77,58 %` při nulové užitečnosti.

Pro vyhodnocení predikce menšinové třídy **`Prší (1)`** proto sledujeme:
* **Pokrytí (`Recall`):** kolik procent skutečně deštivých dnů model dokázal včas zachytit (minimalizuje přehlédnuté deště `FN` – uživatel nezmokne).
* **Přesnost (`Precision`):** v kolika procentech případů opravdu pršelo, když model vyhlásil déšť (hlídá zbytečné falešné poplachy `FP`).
* **F-míra (`F1-score`):** harmonický průměr `Precision` a `Recall` – hlavní souhrnná metrika pro výběr nejlepšího modelu na nevyvážených datech.

---

## 4. Naměřené výsledky (testovací sada: 28 439 dnů)

Otestovány byly oba požadované algoritmy (**Logistická regrese** a **Random Forest** se 100 stromy, `max_depth=16`, `min_samples_leaf=5`) vždy ve výchozím nastavení i s vyvážením vah tříd (`class_weight="balanced"`):

| Model | Správnost (Accuracy) | Přesnost – Prší (Precision) | Pokrytí – Prší (Recall) | F-míra – Prší (F1) | Přehlédnutý déšť (`FN`) | Čas trénování |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistická regrese (výchozí)** | 0,8494 | 0,7340 | 0,5144 | 0,6049 | 3 096 | **0,47 s** |
| **Logistická regrese (`balanced`)** | 0,7942 | 0,5279 | **0,7765** | 0,6285 | **1 425** | 0,50 s |
| **Random Forest (výchozí)** | **0,8509** | **0,7937** | 0,4527 | 0,5766 | 3 489 | 4,48 s |
| **Random Forest (`balanced`)** | 0,8111 | 0,5569 | 0,7688 | **0,6459** | 1 474 | 4,71 s |

---

## 5. Nejdůležitější atributy modelu (Random Forest `balanced`)

Důležitost atributů (`feature_importances_`) ukazuje, jak velký podíl mají jednotlivé veličiny na snižování nečistoty (Gini) napříč všemi 100 stromy:

1. **`Humidity3pm` (odpolední vlhkost):** **21,55 %**
2. **`Sunshine` (sluneční svit):** **8,80 %**
3. **`Cloud3pm` (odpolední oblačnost):** **6,54 %**
4. **`Rainfall` (dnešní srážky):** **6,17 %**
5. **`Pressure3pm` (odpolední tlak):** **6,00 %**
6. **`WindGustSpeed` (nárazy větru):** **5,38 %**
7. **`Pressure9am` (ranní tlak):** **5,05 %**
8. **`Humidity9am` (ranní vlhkost):** **4,94 %**

> **Fyzikální interpretace:** Odpolední měření (`3pm`) mají systematicky vyšší váhu než ranní měření (`9am`), protože jsou časově blíže následujícímu dni.

---

## 6. Závěr

1. **Vliv nevyváženosti tříd:** Oba výchozí modely dosahují vysoké celkové správnosti (~85 %), ale přehlédnou přibližně polovinu všech deštivých dnů (`Recall` jen 45–51 %, přes 3 000 přehlédnutých dešťů).
2. **Přínos `class_weight="balanced"`:** Vyvážení vah dramaticky sníží počet přehlédnutých dešťů (z ~3 500 pod 1 500) a zvedne `Recall` k **77 %** u obou algoritmů za cenu nižší `Precision` (~53–56 %, více falešných poplachů).
3. **Srovnání algoritmů:**
   * **Random Forest (`balanced`)** dosahuje nejlepšího kompromisu podle **F-míry (`0,6459`)** i vyšší přesnosti při téměř stejném pokrytí jako vyvážená Logistická regrese, protože dokáže zachytit nelineární kombinace (např. vysoká vlhkost + pokles tlaku). Je proto uložen jako finální model (`model_pocasi.joblib` a `model_pocasi.pkl`).
   * **Logistická regrese** je však téměř **10× rychlejší** na trénování (`0,5 s` vs. `4,7 s`) a tvoří velmi silný lineární baseline.
4. **Možné další vylepšení:** Pro produkční předpověď počasí by bylo vhodné rozdělit data chronologicky podle roku (místo náhodného splitu) a přidat gradient boosting (např. `HistGradientBoostingClassifier`).

---

## 7. Spuštění a reprodukovatelnost

```bash
cd du-klasifikace
uv run python main.py
```
