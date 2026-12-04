"""
Sucht alle CSV-Dateien in einem Ordner,
erstellt für jede Datei EINEN Plot (alle Variablen in unterschiedlichen Farben)
und speichert die Bilder im Ordner  Histogramme  (bei Bedarf Unterordner anlegen).

Der Ordner Output/ wird relativ zu dem Ordner gesucht, in dem du das Skript startest.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # kein Fenster nötig, es wird nur gespeichert
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

EINGABE_ORDNER = Path("../Output") / "standardized_short_test"
AUSGABE_ORDNER = Path("Histogramme") / "standardized_short_test"

# Spalten, die ausgewertet werden (Namen wie in den CSV-Dateien)
VARIABLEN = [
    "Situation", "Emotion", "Physiology", "Cognition",
    "Behavior", "Attention", "Motivation",
]
ZEITSPALTE = "datetime"
WERT_MIN, WERT_MAX = -100, 100


def daten_laden(pfad, sep):
    df = pd.read_csv(pfad, sep=sep)

    fehlend = [c for c in VARIABLEN + [ZEITSPALTE] if c not in df.columns]
    if fehlend:
        raise ValueError(f"Spalten fehlen: {fehlend} (vorhanden: {list(df.columns)})")

    df[ZEITSPALTE] = pd.to_datetime(df[ZEITSPALTE])
    for c in VARIABLEN:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values(ZEITSPALTE).reset_index(drop=True)


def histogramm_zeichnen(ax, df, farben, binbreite):
    """Alle Variablen in einem Plot: pro Bin stehen die Balken nebeneinander."""
    bins = np.arange(WERT_MIN, WERT_MAX + binbreite, binbreite)
    n = len(VARIABLEN)
    balkenbreite = binbreite * 0.9 / n  # 10 % Lücke zwischen den Bins

    for i, k in enumerate(VARIABLEN):
        x = df[k].dropna()
        anzahl, _ = np.histogram(x, bins=bins)
        links = bins[:-1] + i * balkenbreite
        ax.bar(links, anzahl, width=balkenbreite, align="edge",
               color=farben[k],
               label=f"{k} (MW={x.mean():.1f}, Schiefe={stats.skew(x):.2f})")

    ax.set_xlim(WERT_MIN - binbreite * 0.2, WERT_MAX + binbreite * 0.2)
    ax.set_xlabel("Wert")
    ax.set_ylabel("Anzahl")
    ax.legend()


def zeitverlauf_zeichnen(ax, df, farben):
    """Alle Variablen als Linien in einem Plot."""
    for k in VARIABLEN:
        ax.plot(df[ZEITSPALTE], df[k], "o-", color=farben[k],
                ms=3, lw=1, alpha=0.8, label=k)
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_ylim(WERT_MIN - 5, WERT_MAX + 5)
    ax.set_xlabel("Zeit")
    ax.set_ylabel("Wert")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))


def eine_datei_bearbeiten(pfad, ausgabe_ordner, args):
    df = daten_laden(pfad, args.sep)
    farben = dict(zip(VARIABLEN, plt.cm.tab10(np.arange(len(VARIABLEN)))))

    fig, ax = plt.subplots(figsize=(14, 7))
    if args.modus == "histogramm":
        histogramm_zeichnen(ax, df, farben, args.binbreite)
        ax.set_title(f"Verteilung der Eingabewerte: {pfad.stem} (n={len(df)})")
        endung = "_histogramm.png"
    else:
        zeitverlauf_zeichnen(ax, df, farben)
        ax.set_title(f"Zeitverlauf der Eingabewerte: {pfad.stem} (n={len(df)})")
        endung = "_zeit.png"

    fig.tight_layout()
    ziel = ausgabe_ordner / (pfad.stem + endung)
    fig.savefig(ziel, dpi=args.dpi)
    plt.close(fig)  # Speicher freigeben, wichtig bei vielen Dateien
    return ziel


def main():
    p = argparse.ArgumentParser(description="Alle CSVs eines Ordners -> je ein Plot")
    p.add_argument("--eingabe", default=str(EINGABE_ORDNER), help=f"Ordner mit den CSV-Dateien (Standard: {EINGABE_ORDNER})")
    p.add_argument("--ausgabe", default=str(AUSGABE_ORDNER), help=f"Ordner für die Bilder (Standard: {AUSGABE_ORDNER})")
    p.add_argument("--sep", default=",", help="Trennzeichen der CSVs (Standard: Komma; bei deutschem Excel-Export oft ';')")
    p.add_argument("--modus", choices=["histogramm", "zeit"], default="histogramm")
    p.add_argument("--binbreite", type=int, default=10, help="Breite der Histogramm-Bins (Standard: 10)")
    p.add_argument("--dpi", type=int, default=150)
    args = p.parse_args()

    eingabe_ordner = Path(args.eingabe)
    ausgabe_ordner = Path(args.ausgabe)

    if not eingabe_ordner.is_dir():
        raise SystemExit(f"Ordner nicht gefunden: {eingabe_ordner.resolve()}\n"
                         f"Starte das Skript aus dem Ordner, der 'Output' enthält, "
                         f"oder gib den Ordner mit --eingabe an.")

    dateien = sorted(eingabe_ordner.glob("*.csv"))
    if not dateien:
        raise SystemExit(f"Keine CSV-Dateien gefunden in: {eingabe_ordner.resolve()}")

    ausgabe_ordner.mkdir(parents=True, exist_ok=True)

    fertig, fehler = 0, 0
    for pfad in dateien:
        try:
            ziel = eine_datei_bearbeiten(pfad, ausgabe_ordner, args)
            print(f"OK      {pfad.name} -> {ziel}")
            fertig += 1
        except Exception as e:  # eine kaputte Datei soll nicht alle anderen stoppen
            print(f"FEHLER  {pfad.name}: {e}")
            fehler += 1

    print(f"\nFertig: {fertig} Bilder gespeichert in '{ausgabe_ordner}', {fehler} Fehler.")


if __name__ == "__main__":
    main()