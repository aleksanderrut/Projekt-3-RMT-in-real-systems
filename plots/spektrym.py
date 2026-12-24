from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Foldery
FOLDER_WYKRESY = Path(__file__).resolve().parent
FOLDER = FOLDER_WYKRESY.parent / "data"

# PARAMETRY POSZCZEGÓLNYCH WIDM
WIDMA = [
    {"L": 14, "J": 1.0, "J2": 0.5, "Delta": 0.75, "g": 0.5,
     "mag": 0, "PBC": True, "color": "darkorange"},

    {"L": 14, "J": 1.0, "J2": 0.5, "Delta": 0.75, "g": 0.5,
     "mag": "all", "PBC": True, "color": "royalblue"},
]

# Ustawienia wykresu
FIGSIZE = (9, 6)
ROZMIAR_PUNKTOW = 20

# Zakresy osi (None oznacza automatyczny zakres)
X_LIM = (-50,16450)
Y_LIM = (-6, 6)

# Normalizacja indeksu wartości własnej
NORMALIZACJA_N = False

# WYKRES
plt.figure(figsize=FIGSIZE)

for parametry in WIDMA:

    L = parametry["L"]
    J = parametry["J"]
    J2 = parametry["J2"]
    Delta = parametry["Delta"]
    g = parametry["g"]
    mag = parametry["mag"]
    PBC = str(parametry["PBC"]).lower()
    color = parametry["color"]

    # Nazwa pliku
    filename = (
        f"widmo_L{L}_J{J}_J2{J2}_Delta{Delta}"
        f"_g{g}_mag{mag}_PBC{PBC}.data"
    )

    filepath = FOLDER / filename

    # Sprawdzenie dostępności pliku
    if not filepath.exists():
        print(f"Nie znaleziono pliku: {filepath}")
        continue

    # Wczytanie widma
    eigenvalues = np.atleast_1d(np.loadtxt(filepath))
    n = np.arange(len(eigenvalues))

    # Normalizacja indeksu wartości własnej
    if NORMALIZACJA_N:
        n = n / max(len(eigenvalues) - 1, 1)

    # Opis widma w legendzie
    label = (
        rf"$L={L},\ J={J},\ J_2={J2},\ "
        rf"\Delta={Delta},\ g={g}$"
        f", mag={mag}, PBC={PBC}"
    )

    # Rysowanie widma
    plt.scatter(
        n,
        eigenvalues,
        s=ROZMIAR_PUNKTOW,
        color=color,
        label=label
    )

# Opisy osi
if NORMALIZACJA_N:
    plt.xlabel(r"Znormalizowany indeks $n/(N-1)$", fontsize=16)
else:
    plt.xlabel("Numer wartości własnej n", fontsize=16)

plt.ylabel("Energia $E_n$", fontsize=16)

plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

plt.title("Widmo wartości własnych Hamiltonianu", fontsize=18)

# Ustawienie zakresów osi
if X_LIM is not None:
    plt.xlim(X_LIM)

if Y_LIM is not None:
    plt.ylim(Y_LIM)

plt.legend(fontsize=11, loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

# ZAPIS
plot_path = FOLDER_WYKRESY / "porownanie_widm.png"

plt.savefig(plot_path, dpi=300)

print("Wykres zapisany do:")
print(plot_path)

plt.show()