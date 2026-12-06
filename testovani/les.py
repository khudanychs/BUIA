from collections import Counter
import math
import random

# Importujeme funkce, které jsme si sami napsali v strom.py (žádná ML knihovna!)
from strom import Node, postav_strom, predikuj_jeden


class MujRandomForest:
    """Náhodný les v čistém Pythonu = kolekce různorodých rozhodovacích stromů + hlasování."""

    def __init__(self, n_trees: int = 25, max_depth: int = 5, seed: int = 42) -> None:
        self.n_trees = n_trees              # kolik stromů v lese zasadíme (v sklearn: n_estimators)
        self.max_depth = max_depth          # maximální hloubka každého jednotlivého stromu
        self.seed = seed                    # seed pro reprodukovatelnost (v sklearn: random_state)
        self.stromy: list[Node] = []        # seznam kořenů všech natrénovaných stromů

    def fit(self, X: list[list[float]], y: list[int]) -> None:
        """Natrénuje `n_trees` různých stromů pomocí Bootstrapu + náhodného výběru sloupců."""
        rng = random.Random(self.seed)      # vlastní izolovaný generátor náhodných čísel
        n_samples = len(X)                  # počet trénovacích řádků
        n_features = len(X[0])              # počet sloupců

        # Klasické pravidlo pro Random Forest v klasifikaci:
        # v každém uzlu smí strom koukat jen na sqrt(počet_sloupců) náhodných sloupců
        max_features = max(1, int(math.sqrt(n_features)))

        self.stromy = []
        for _ in range(self.n_trees):
            # TRIK 1 – BOOTSTRAPPING (výběr řádků s opakováním):
            # Vybereme `n_samples` náhodných indexů ze 0..n-1. Některé řádky se zopakují 2x–3x,
            # jiné (~37 %) se do tohoto stromu vůbec nedostanou -> každý strom vidí jiný pohled na data!
            indexy = rng.choices(range(n_samples), k=n_samples)
            X_boot = [X[i] for i in indexy]
            y_boot = [y[i] for i in indexy]

            # TRIK 2 – FEATURE SUBSAMPLING:
            # Předáme `max_features`, takže v každém uzlu strom dostane jen náhodnou hrstku sloupců.
            # Díky tomu se všechny stromy neslepí do stejného tvaru kolem 1 nejsilnějšího sloupce.
            strom = postav_strom(
                X_boot,
                y_boot,
                max_depth=self.max_depth,
                max_features=max_features,
                rng=rng,
            )
            self.stromy.append(strom)

    def predict_jeden(self, x: list[float]) -> int:
        """Nechá všechny stromy v lese hlasovat a vyhraje nejčastější třída (Majority Vote)."""
        # Každý strom v lese vydá svůj tip (seznam např. [1, 1, 2, 1, 1, ...])
        hlasy = [predikuj_jeden(strom, x) for strom in self.stromy]

        # Counter spočítá hlasy pro každou třídu a most_common(1)[0][0] vrátí vítěze
        return Counter(hlasy).most_common(1)[0][0]

    def predict(self, X: list[list[float]]) -> list[int]:
        """Predikuje třídu pro celý seznam vstupů (stejné API jako v scikit-learn)."""
        return [self.predict_jeden(radek) for radek in X]


# =====================================================================
# TEST NA DATASETU KOSATCŮ (IRIS) A POROVNÁNÍ SE SCIKIT-LEARN
# =====================================================================
if __name__ == "__main__":
    from sklearn.datasets import load_iris
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split

    # Načteme Iris (150 květin, 4 rozměry, 3 druhy kosatců) a převedeme na obyčejné Python listy
    iris = load_iris()
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data.tolist(),
        iris.target.tolist(),
        test_size=0.2,
        random_state=42,
    )

    # 1. Náš vlastní čistě Pythonový Random Forest
    muj_les = MujRandomForest(n_trees=25, max_depth=5, seed=42)
    muj_les.fit(X_train, y_train)
    moje_predikce = muj_les.predict(X_test)
    moje_acc = accuracy_score(y_test, moje_predikce)

    # 2. Pro srovnání: oficiální RandomForestClassifier ze scikit-learn
    sk_les = RandomForestClassifier(n_estimators=25, max_depth=5, random_state=42)
    sk_les.fit(X_train, y_train)
    sk_predikce = sk_les.predict(X_test)
    sk_acc = accuracy_score(y_test, sk_predikce)

    print(f"Náš vlastní Random Forest (pure Python) – Accuracy: {moje_acc:.4f}")
    print(f"Scikit-learn RandomForestClassifier     – Accuracy: {sk_acc:.4f}")

    # Podíváme se detailně na hlasování našich 25 stromů pro první testovací květinu
    prvni_kvetina = X_test[0]
    hlasy = [predikuj_jeden(s, prvni_kvetina) for s in muj_les.stromy]
    print(f"\nHlasování 25 stromů pro 1. testovací kosatec: {dict(Counter(hlasy))}")
    print(f"Verdikt lesa: {iris.target_names[muj_les.predict_jeden(prvni_kvetina)]} "
          f"(skutečnost: {iris.target_names[y_test[0]]})")
