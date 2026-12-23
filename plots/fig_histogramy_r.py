from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

# Foldery
FOLDER_WYKRESY = Path(__file__).resolve().parent
FOLDER = FOLDER_WYKRESY.parent / "data"

# PARAMETRY POSZCZEGÓLNYCH HISTOGRAMÓW
HISTOGRAMY = [
    {"L": 14, "J": 1.0, "J2": 0.0, "Delta": 0.75, "g": 1.0,
     "mag": "all", "PBC": True, "bin": 0.01},
    {"L": 14, "J": 1.0, "J2": 0.0, "Delta": 0.75, "g": 1.0,
     "mag": "-1", "PBC": True, "bin": 0.01},
         {"L": 14, "J": 1.0, "J2": 0.0, "Delta": 0.75, "g": 1.0,
     "mag": "-1", "PBC": False, "bin": 0.01},
]

# Wygląd histogramów
FIGSIZE = (10, 6)
ROZMIAR_PUNKTOW = 7
ALPHA_SLUPKOW = 0.18
GRUBOSC_RAMKI = 0.8

# Zakresy osi
X_LIM = (0, 1)
Y_LIM = (0, None)

# Krzywe teoretyczne
POKAZ_GOE = True
POKAZ_POISSON = True
N_TEORIA = 2000


def P_GOE(r):
    return (27 / 4) * (r**2 + r) / (1 + r + r**2)**(5 / 2)


def P_Poisson(r):
    return 2 / (1 + r)**2


def main():
    fig, ax = plt.subplots(figsize=FIGSIZE)

    # Automatyczna paleta kolorów
    kolory = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    # Wczytanie histogramów
    dane = []

    for i, p in enumerate(HISTOGRAMY):
        L = p["L"]
        J = p["J"]
        J2 = p["J2"]
        Delta = p["Delta"]
        g = p["g"]
        mag = p["mag"]
        PBC = str(p["PBC"]).lower()
        bin_width = p["bin"]

        # Automatyczny wybór koloru
        kolor = kolory[i % len(kolory)]

        filename = (
            f"histogram_r_L{L}_J{J}_J2{J2}_Delta{Delta}_g{g}"
            f"_mag{mag}_PBC{PBC}_bin{bin_width}.data"
        )
        filepath = FOLDER / filename

        # Obsługa starszych nazw plików dla całego widma
        if not filepath.exists():
            starszy_plik = FOLDER / filename.replace(
                f"_bin{bin_width}.data",
                f"_fraction1.0_bin{bin_width}.data"
            )
            if starszy_plik.exists():
                filepath = starszy_plik

        if not filepath.exists():
            print(f"Nie znaleziono pliku: {filepath}")
            continue

        x, y = np.loadtxt(filepath, ndmin=2).T
        dane.append((p, x, y, kolor))

    if not dane:
        plt.close(fig)
        raise FileNotFoundError(f"Nie wczytano żadnego histogramu z: {FOLDER}")

    # Wspólne parametry w tytule, różniące się w legendzie
    pola = {
        "L": "L",
        "J": "J",
        "J2": r"$J_2$",
        "Delta": r"$\Delta$",
        "g": "g",
        "mag": "mag",
        "PBC": "PBC",
        "bin": "bin"
    }

    def opis(p, klucz):
        wartosc = str(p[klucz]).lower() if klucz == "PBC" else p[klucz]
        return f"{pola[klucz]} = {wartosc}"

    wspolne = [
        k for k in pola
        if all(p[k] == dane[0][0][k] for p, _, _, _ in dane)
    ]

    rozne = [k for k in pola if k not in wspolne]

    for p, x, y, kolor in dane:
        label = ", ".join(opis(p, k) for k in rozne) or "Histogram"

        # Słupki histogramu
        ax.bar(
            x, y,
            width=p["bin"],
            align="center",
            facecolor=to_rgba(kolor, ALPHA_SLUPKOW),
            edgecolor=kolor,
            linewidth=GRUBOSC_RAMKI,
            zorder=2
        )

        # Punkty na szczytach słupków
        ax.plot(
            x, y,
            color=kolor,
            linestyle="None",
            marker="o",
            markersize=ROZMIAR_PUNKTOW,
            label=label,
            zorder=3
        )

    # Krzywe teoretyczne
    r_teoria = np.linspace(0, 1, N_TEORIA)

    if POKAZ_GOE:
        ax.plot(
            r_teoria, P_GOE(r_teoria),
            color="black",
            linestyle="-",
            linewidth=2,
            label=r"GOE: $P(\tilde{r})=\frac{27}{4}\frac{\tilde{r}^2+\tilde{r}}{(1+\tilde{r}+\tilde{r}^2)^{5/2}}$",
            zorder=10
        )

    if POKAZ_POISSON:
        ax.plot(
            r_teoria, P_Poisson(r_teoria),
            color="black",
            linestyle="--",
            linewidth=2,
            label=r"Poisson: $P(\tilde{r})=\frac{2}{(1+\tilde{r})^2}$",
            zorder=10
        )

    # Formatowanie wykresu
    tytul = "Rozkład gap ratio"

    if wspolne:
        tytul += "\n" + ", ".join(opis(dane[0][0], k) for k in wspolne)

    ax.set_title(tytul, fontsize=14)
    ax.set_xlabel(r"$\tilde{r}$", fontsize=15)
    ax.set_ylabel(r"$P(\tilde{r})$", fontsize=15)
    ax.tick_params(labelsize=12)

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
    plot_path = FOLDER_WYKRESY / "porownanie_histogramow_r.png"

    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    print(f"Zapisano wykres: {plot_path}")

    plt.show()


if __name__ == "__main__":
    main()