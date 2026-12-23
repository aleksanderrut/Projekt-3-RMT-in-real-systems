from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Foldery
FOLDER_WYKRESY = Path(__file__).resolve().parent
FOLDER = FOLDER_WYKRESY.parent / "data"

# Zmienna na osi X
OS_X = "g"

# PARAMETRY POSZCZEGÓLNYCH KRZYWYCH
KRZYWE = [
    {"L": 12, "J": 1.0, "Delta": 0.75, "J2": 0.0,
     "mag": -1, "PBC": False},

    {"L": 14, "J": 1.0, "Delta": 0.75, "J2": 0.0,
     "mag": -1, "PBC": False},

    {"L": 16, "J": 1.0, "Delta": 0.75, "J2": 0.0,
     "mag": -1, "PBC": False},
]

# Wygląd wykresu
FIGSIZE = (10, 6)
ROZMIAR_PUNKTOW = 6
GRUBOSC_LINII = 1.5

# Zakresy osi
X_LIM = (0.0,1.5)
Y_LIM = (0.3, 0.7)

# Poziomy odniesienia
POKAZ_GOE = True
POKAZ_POISSON = True

R_GOE = 0.5307
R_POISSON = 2 * np.log(2) - 1


def main():
    fig, ax = plt.subplots(figsize=FIGSIZE)
    kolory = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # Kolejność kolumn: g, J2, L, r_mean
    kolumny = {"g": 0, "J2": 1, "L": 2}

    if OS_X not in kolumny:
        raise ValueError('OS_X musi mieć wartość "g", "J2" lub "L"')

    dane = []

    for p in KRZYWE:
        J = p["J"]
        Delta = p["Delta"]
        mag = p["mag"]
        PBC = str(p["PBC"]).lower()

        # Nazwa pliku
        filename = (
            f"gap_ratio_mean_J{J}_Delta{Delta}_mag{mag}_PBC{PBC}.data"
        )
        filepath = FOLDER / filename

        # Obsługa starszych nazw plików
        if not filepath.exists():
            starszy_plik = FOLDER / f"{Path(filename).stem}_fraction1.0.data"

            if starszy_plik.exists():
                filepath = starszy_plik

        if not filepath.exists():
            print(f"Nie znaleziono pliku: {filepath}")
            continue

        # Wczytanie danych
        wyniki = np.loadtxt(filepath, ndmin=2)

        if wyniki.shape[1] != 4:
            raise ValueError(f"Oczekiwano 4 kolumn w pliku: {filepath}")

        # Wybór odpowiednich parametrów
        maska = np.ones(len(wyniki), dtype=bool)

        for parametr, kolumna in kolumny.items():
            if parametr != OS_X:
                maska &= np.isclose(
                    wyniki[:, kolumna],
                    p[parametr],
                    rtol=0,
                    atol=1e-10
                )

        wybrane = wyniki[maska]

        if len(wybrane) == 0:
            print(f"Brak wyników dla: {p}")
            continue

        # Dane na osie X i Y
        x = wybrane[:, kolumny[OS_X]]
        y = wybrane[:, 3]

        # Sortowanie względem osi X
        indeksy = np.argsort(x)
        x = x[indeksy]
        y = y[indeksy]

        dane.append((p, x, y))

        print(f"Wczytano {len(x)} punktów z: {filepath.name}")

    if not dane:
        plt.close(fig)
        raise ValueError("Nie znaleziono wyników dla zadanych parametrów.")

    # Opisy parametrów
    pola = {
        "L": "L",
        "J": "J",
        "J2": r"$J_2$",
        "Delta": r"$\Delta$",
        "g": "g",
        "mag": "mag",
        "PBC": "PBC"
    }

    def opis(p, klucz):
        wartosc = str(p[klucz]).lower() if klucz == "PBC" else p[klucz]
        return f"{pola[klucz]} = {wartosc}"

    # Wspólne parametry w tytule
    wspolne = [
        k for k in pola
        if k != OS_X
        and all(p[k] == dane[0][0][k] for p, _, _ in dane)
    ]

    # Różniące się parametry w legendzie
    rozne = [
        k for k in pola
        if k != OS_X and k not in wspolne
    ]

    # Rysowanie krzywych
    for i, (p, x, y) in enumerate(dane):

        kolor = kolory[i % len(kolory)]
        label = ", ".join(opis(p, k) for k in rozne) or "Wyniki"

        ax.plot(
            x, y,
            color=kolor,
            marker="o",
            markersize=ROZMIAR_PUNKTOW,
            linewidth=GRUBOSC_LINII,
            label=label
        )

    # Poziom odniesienia Wignera-Dysona
    if POKAZ_GOE:
        ax.axhline(
            R_GOE,
            color="black",
            linestyle="-",
            linewidth=1.5,
            label=rf"Wigner-Dyson: $\langle\tilde{{r}}\rangle \approx {R_GOE:.4f}$"
        )

    # Poziom odniesienia Poissona
    if POKAZ_POISSON:
        ax.axhline(
            R_POISSON,
            color="black",
            linestyle="--",
            linewidth=1.5,
            label=rf"Poisson: $\langle\tilde{{r}}\rangle \approx {R_POISSON:.4f}$"
        )

    # Tytuł zawierający tylko wspólne parametry
    tytul = ", ".join(opis(dane[0][0], k) for k in wspolne)

    ax.set_title(tytul, fontsize=14)

    # Opisy osi
    ax.set_xlabel(pola[OS_X], fontsize=15)
    ax.set_ylabel(r"$\langle\tilde{r}\rangle$", fontsize=15)

    ax.tick_params(labelsize=12)

    if OS_X == "L":
        ax.set_xticks(
            np.unique(np.concatenate([x for _, x, _ in dane]))
        )

    # Zakresy osi
    if X_LIM is not None:
        ax.set_xlim(*X_LIM)

    if Y_LIM is not None:
        ax.set_ylim(*Y_LIM)

    ax.legend(fontsize=11)
    ax.grid(alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()

    # ZAPIS
    FOLDER_WYKRESY.mkdir(parents=True, exist_ok=True)

    plot_path = FOLDER_WYKRESY / f"gap_ratio_mean_vs_{OS_X}.png"

    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Zapisano wykres: {plot_path}")

    plt.show()


if __name__ == "__main__":
    main()