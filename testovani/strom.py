from collections import Counter
from dataclasses import dataclass
import random


# Dataset přímo ze slidu 6–8 (rajčata vs. jablka):
# Každý řádek = [průměr v cm, hmotnost v kg]
FEATURE_NAMES = ["prumer_cm", "hmotnost_kg"]

X_OVOCE = [
    [5.0, 0.04],  # rajče
    [6.5, 0.06],  # rajče
    [2.2, 0.06],  # rajče
    [2.2, 0.11],  # rajče
    [4.6, 0.11],  # rajče
    [1.1, 0.15],  # rajče
    [7.2, 0.15],  # jablko
    [4.2, 0.18],  # jablko
    [6.2, 0.21],  # jablko
    [2.6, 0.23],  # jablko
    [5.0, 0.28],  # jablko
]

# 0 = rajče, 1 = jablko
Y_OVOCE = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
CLASS_NAMES = {0: "rajče", 1: "jablko"}


@dataclass  # automaticky vygeneruje konstruktor __init__ a výpis __repr__ (jako #[derive(Debug)] v Rustu)
class Node:
    """Jeden uzel binárního rozhodovacího stromu.

    V Rustu by to byl enum: Leaf(i32) | Split { feature_idx, threshold, left: Box<Node>, right: Box<Node> }.
    V Pythonu se to často zapisuje jedním structem (dataclass) s volitelnými poli (None = Rust Option::None).
    """

    feature_idx: int | None = None   # index sloupce, na který se uzel ptá (např. 1 = hmotnost_kg)
    threshold: float | None = None   # prahová hodnota podmínky (např. 0.15)
    left: "Node | None" = None       # levý potomek: když x[feature_idx] <= threshold (ANO)
    right: "Node | None" = None      # pravý potomek: když x[feature_idx] >  threshold (NE)
    predikce: int | None = None      # finální třída (nastaveno jen u listů, u rozcestníků je None)


def vytiskni_strom(node: Node, feature_names: list[str] = FEATURE_NAMES, indent: str = "") -> None:
    """Rekurzivně vykreslí naučený binární strom v terminálu."""
    if node.predikce is not None:
        # Jsme v listu -> vypíšeme verdikt a rekurze zde končí
        nazev = CLASS_NAMES.get(node.predikce, str(node.predikce))
        print(f"{indent}==> LIST: {nazev}")
        return

    name = feature_names[node.feature_idx]
    print(f"{indent}[ {name} <= {node.threshold:.3f} ? ]")
    print(f"{indent}├── ANO:")
    vytiskni_strom(node.left, feature_names, indent + "│   ")
    print(f"{indent}└── NE:")
    vytiskni_strom(node.right, feature_names, indent + "    ")


# =====================================================================
# 1. MĚŘENÍ NEČISTOTY (GINI IMPURITY)
# =====================================================================
def gini(y: list[int]) -> float:
    """Změří „chaos“ v hromádce štítků: 0.0 = 100% čistá, 0.5 = 50/50 mix.

    Vzorec: 1 - suma(p_c^2), kde p_c je podíl třídy c v hromádce.
    """
    if not y:                        # prázdný list je v Pythonu "falsy" (jako y.is_empty())
        return 0.0

    counts = Counter(y)              # vytvoří slovník {třída: počet_výskytů} (jako HashMap<i32, usize>)
    n = len(y)                       # celkový počet prvků v hromádce

    impurity = 1.0                   # začínáme na 1 a odečítáme čtverce pravděpodobností
    for count in counts.values():    # projdeme počty jednotlivých tříd
        p = count / n                # pravděpodobnost třídy (dělení `/` v Pythonu vrací vždy float)
        impurity -= p ** 2           

    return impurity


# =====================================================================
# 2. HLEDÁNÍ NEJLEPŠÍ OTÁZKY (BRUTEFORCE PŘES SLOUPCE A PRAHY)
# =====================================================================
def najdi_nejlepsi_rez(
    X: list[list[float]],
    y: list[int],
    max_features: int | None = None,
    rng: random.Random | None = None,
) -> tuple[int | None, float | None]:
    """Vyzkouší všechny povolené sloupce a prahy, vrátí řez s nejnižším váženým Gini.

    Parametry `max_features` a `rng` jsou tu připravené pro Random Forest (les.py):
    - pro jeden strom (max_features=None) se zkouší VŠECHNY sloupce,
    - pro Random Forest se v každém uzlu vybere jen náhodná podmnožina sloupců.
    """
    n_samples = len(y)                      # počet řádků (vzorků) v aktuálním uzlu
    n_features = len(X[0])                  # počet sloupců (vlastností)

    # Rozhodneme, které sloupce smíme v tomto uzlu testovat
    feature_indices = list(range(n_features))  # [0, 1, ..., n_features - 1]
    if max_features is not None and max_features < n_features:
        # Random Forest trik: vybereme náhodných `max_features` sloupců bez opakování
        generator = rng if rng is not None else random
        feature_indices = generator.sample(feature_indices, max_features)

    best_gini = float("inf")                # hledáme minimum -> startujeme na +nekonečnu (f64::INFINITY)
    best_feature: int | None = None
    best_threshold: float | None = None

    # Vnější smyčka: vyzkoušíme každý povolený sloupec
    for feature_idx in feature_indices:
        # Vytáhneme unikátní hodnoty v tomto sloupci a seřadíme je vzestupně
        # set(...) vyhodí duplicity 
        hodnoty = sorted(set(radek[feature_idx] for radek in X))

        # Jako kandidátní prahy vezmeme středy mezi sousedními hodnotami (stejně to dělá scikit-learn)
        # Př.: pro hodnoty [0.11, 0.15] zkusíme práh 0.13 -> pěkně rozdělí data uprostřed mezery
        prahy = [(hodnoty[i] + hodnoty[i + 1]) / 2.0 for i in range(len(hodnoty) - 1)]

        # Vnitřní smyčka: vyzkoušíme každý kandidátní práh
        for threshold in prahy:
            y_left: list[int] = []          # sem půjdou štítky splňující x[feature_idx] <= threshold
            y_right: list[int] = []         # sem půjde zbytek (> threshold)

            # zip(X, y) prochází řádek vlastností a jeho štítek ruku v ruce 
            for radek, label in zip(X, y):
                if radek[feature_idx] <= threshold:
                    y_left.append(label)
                else:
                    y_right.append(label)

            # Pokud by jedna z větví zůstala prázdná, řez nic nerozdělil -> přeskočíme
            if not y_left or not y_right:
                continue

            # Vážený průměr Gini obou nových hromádek (váha = podíl prvků, které šly do dané větve)
            vaha_left = len(y_left) / n_samples
            vaha_right = len(y_right) / n_samples
            weighted_gini = vaha_left * gini(y_left) + vaha_right * gini(y_right)

            # Našli jsme čistší rozdělení? Uložíme si ho jako nový rekord!
            if weighted_gini < best_gini:
                best_gini = weighted_gini
                best_feature = feature_idx
                best_threshold = threshold

    return best_feature, best_threshold     # vrátí dvojici (tuple), v Pythonu se rozbalí přes `a, b = ...`


# =====================================================================
# 3. REKURZIVNÍ STAVBA STROMU (TRÉNOVÁNÍ = .fit())
# =====================================================================
def postav_strom(
    X: list[list[float]],
    y: list[int],
    depth: int = 0,
    max_depth: int = 3,
    min_samples_split: int = 2,
    max_features: int | None = None,
    rng: random.Random | None = None,
) -> Node:
    """Rekurzivně postaví binární rozhodovací strom (přesně tohle dělá sklearn .fit())."""
    # Nejčastější třída v aktuální hromádce (použije se, pokud se uzel stane listem)
    # most_common(1) vrátí např. [(0, 6)] -> [0][0] vytáhne samotnou třídu `0`
    nejcastejsi_trida = Counter(y).most_common(1)[0][0]

    # BÁZOVÉ PODMÍNKY REKURZE (kdy už dál nedělíme a vytvoříme LIST):
    # 1) Hromádka je už 100% čistá (gini == 0.0 -> všechny prvky mají stejnou třídu)
    # 2) Dosáhli jsme maximální povolené hloubky (hlavní brzda proti přeučení / overfittingu)
    # 3) Máme méně než `min_samples_split` vzorků
    if gini(y) == 0.0 or depth >= max_depth or len(y) < min_samples_split:
        return Node(predikce=nejcastejsi_trida)

    # Najdeme nejlepší otázku, která aktuální uzel rozsekne nejčistěji
    feature_idx, threshold = najdi_nejlepsi_rez(X, y, max_features=max_features, rng=rng)

    # Pojistka: kdyby všechny řádky měly úplně stejná čísla, žádný řez neexistuje -> uděláme list
    if feature_idx is None or threshold is None:
        return Node(predikce=nejcastejsi_trida)

    # Fyzicky rozdělíme data (X i y) do levé a pravé větve podle vítězné otázky
    X_left, y_left = [], []
    X_right, y_right = [], []
    for radek, label in zip(X, y):
        if radek[feature_idx] <= threshold:
            X_left.append(radek)
            y_left.append(label)
        else:
            X_right.append(radek)
            y_right.append(label)

    # REKURZIVNÍ KROK: úplně stejně postavíme levý a pravý podstrom o 1 patro hlouběji (depth + 1)
    levy_podstrom = postav_strom(
        X_left, y_left, depth + 1, max_depth, min_samples_split, max_features, rng
    )
    pravy_podstrom = postav_strom(
        X_right, y_right, depth + 1, max_depth, min_samples_split, max_features, rng
    )

    # Vrátíme rozcestník napojený na oba podstromy
    return Node(
        feature_idx=feature_idx,
        threshold=threshold,
        left=levy_podstrom,
        right=pravy_podstrom,
    )


# =====================================================================
# 4. PREDIKCE (PRŮCHOD STROMEM = .predict())
# =====================================================================
def predikuj_jeden(node: Node, x: list[float]) -> int:
    """Projde strom od kořene až do listu v čase O(hloubka_stromu)."""
    aktualni = node                         # startujeme v kořeni (root)

    # Dokud nejsme v listu (predikce je pořád None), sestupujeme po hranách dolů
    while aktualni.predikce is None:
        if x[aktualni.feature_idx] <= aktualni.threshold:
            aktualni = aktualni.left        # odpověď ANO -> doleva
        else:
            aktualni = aktualni.right       # odpověď NE  -> doprava

    return aktualni.predikce                # dorazili jsme do listu -> vracíme verdikt


# =====================================================================
# UKÁZKA A POROVNÁNÍ SE SCIKIT-LEARN
# =====================================================================
if __name__ == "__main__":
    print("=== 1. Test funkce Gini ===")
    print("Čistá [0, 0, 0]:", gini([0, 0, 0]))
    print("Chaos [0, 0, 1, 1]:", gini([0, 0, 1, 1]))
    print("Celý dataset ovoce:", round(gini(Y_OVOCE), 4))

    print("\n=== 2. Náš vlastní rozhodovací strom (čistý Python) ===")
    koren = postav_strom(X_OVOCE, Y_OVOCE, max_depth=3)
    vytiskni_strom(koren)

    # Otestujeme nový neznámý kus ovoce (otazník ze slidu 8: průměr 7.5 cm, hmotnost 0.12 kg)
    otaznik = [7.5, 0.12]
    tip = predikuj_jeden(koren, otaznik)
    print(f"\nPredikce pro neznámý bod {otaznik}: {CLASS_NAMES[tip]}")

    # Porovnání se skutečným scikit-learnem na úplně stejných datech
    from sklearn.tree import DecisionTreeClassifier, export_text

    sk_tree = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=42)
    sk_tree.fit(X_OVOCE, Y_OVOCE)
    print("\n=== 3. Pro porovnání: strom ze scikit-learn ===")
    print(export_text(sk_tree, feature_names=FEATURE_NAMES))
