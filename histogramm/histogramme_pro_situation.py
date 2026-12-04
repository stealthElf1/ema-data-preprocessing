import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


VARIABLEN = [
    "Situation", "Emotion", "Physiology", "Cognition",
    "Behavior", "Attention", "Motivation",
]

ZEITSPALTE = "datetime"
WERT_MIN, WERT_MAX = -100, 100


def daten_laden(pfad, sep):
    df = pd.read_csv(pfad, sep=sep)

    fehlend = [
        c for c in VARIABLEN + [ZEITSPALTE]
        if c not in df.columns
    ]

    if fehlend:
        sys.exit(
            f"Fehler: Diese Spalten fehlen in der Datei: {fehlend}\n"
            f"Vorhanden sind: {list(df.columns)}"
        )

    df[ZEITSPALTE] = pd.to_datetime(df[ZEITSPALTE])

    for c in VARIABLEN:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df.sort_values(ZEITSPALTE).reset_index(drop=True)


def histogramm_zeichnen(ax, df, farben, binbreite, variable):
    """Erstellt ein Histogramm für eine einzelne Variable."""

    bins = np.arange(WERT_MIN, WERT_MAX, binbreite)
    bins = np.append(bins, WERT_MAX)

    x = df[variable].dropna()

    mittelwert = x.mean()

    schiefe = (
        stats.skew(x)
        if len(x) >= 3 and x.nunique() > 1
        else np.nan
    )

    ax.hist(
        x,
        bins=bins,
        color=farben[variable],
        edgecolor="black",
        alpha=0.8,
        rwidth=0.9,
        label=f"MW={mittelwert:.1f}, Schiefe={schiefe:.2f}"
    )

    ax.set_xlim(WERT_MIN, WERT_MAX)
    ax.set_xlabel("Wert")
    ax.set_ylabel("Anzahl")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)


def zeitverlauf_zeichnen(ax, df, farben):
    """Alle Variablen als Linien in einem Plot."""

    for k in VARIABLEN:
        ax.plot(
            df[ZEITSPALTE], df[k], "o-",
            color=farben[k],
            ms=3, lw=1, alpha=0.8, label=k
        )

    ax.axhline(0, color="grey", lw=0.5)
    ax.set_ylim(WERT_MIN - 5, WERT_MAX + 5)
    ax.set_xlabel("Zeit")
    ax.set_ylabel("Wert")
    ax.tick_params(axis="x", rotation=30)

    ax.legend(
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2)
    )


def main():
    p = argparse.ArgumentParser(
        description="CSV-Datei -> separates Histogramm pro Variable"
    )

    p.add_argument(
        "csv",
        help="Pfad zur CSV-Datei (.csv)"
    )

    p.add_argument(
        "-o", "--ausgabe",
        help="Basisname für die Ausgabebilder"
    )

    p.add_argument(
        "--sep",
        default=",",
        help="Trennzeichen der CSV (Standard: Komma)"
    )

    p.add_argument(
        "--modus",
        choices=["histogramm", "zeit"],
        default="histogramm"
    )

    p.add_argument(
        "--binbreite",
        type=int,
        default=10,
        help="Breite der Histogramm-Bins (Standard: 10)"
    )

    p.add_argument("--dpi", type=int, default=150)

    args = p.parse_args()

    if args.binbreite <= 0:
        p.error("Die Binbreite muss größer als 0 sein.")

    pfad = Path(args.csv)

    if not pfad.is_file():
        sys.exit(f"Datei nicht gefunden: {pfad}")

    ausgabe = (
        Path(args.ausgabe)
        if args.ausgabe
        else pfad.with_name(pfad.stem + "_plot.png")
    )

    df = daten_laden(pfad, args.sep)

    farben = dict(
        zip(VARIABLEN, plt.cm.tab10(np.arange(len(VARIABLEN))))
    )

    if args.modus == "histogramm":

        # Für jede Variable ein eigenes Histogramm erstellen
        for variable in VARIABLEN:

            fig, ax = plt.subplots(figsize=(10, 6))

            histogramm_zeichnen(
                ax, df, farben, args.binbreite, variable
            )

            n = df[variable].count()

            ax.set_title(
                f"Verteilung: {variable} – {pfad.stem} (n={n})"
            )

            ziel = ausgabe.with_name(
                f"{variable}_histogramm_{pfad.stem}.png"
            )

            fig.tight_layout()
            fig.savefig(ziel, dpi=args.dpi)
            plt.close(fig)

            print(f"Bild gespeichert: {ziel}")

    else:

        # Zeitverlauf weiterhin gemeinsam darstellen
        fig, ax = plt.subplots(figsize=(14, 7))

        zeitverlauf_zeichnen(ax, df, farben)

        ax.set_title(
            f"Zeitverlauf der Eingabewerte: {pfad.stem} (n={len(df)})"
        )

        fig.tight_layout()
        fig.savefig(ausgabe, dpi=args.dpi)
        plt.close(fig)

        print(f"Bild gespeichert: {ausgabe}")


if __name__ == "__main__":
    main()