import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
import json

INPUT_ORDNER = Path("Output") / "Splitted_and_cleansed"
OUTPUT_ORDNER = Path("Output") / "BoxCox"

VARIABLEN = [
    "Situation", "Emotion", "Physiology", "Cognition",
    "Behavior", "Attention", "Motivation",
]

def adjust_values(df):
    # Box Cox erlaubt nur Werte > 0. Die EMA-Daten Werte bewegen sich im Intervall [ -100 ; 100 ].
    # Demnach müssen wir den Wertebereich um +101 verschieben und kriegen den neuen Wertebereich [ 1 ; 201 ].
    for var in VARIABLEN:
        df[var] = df[var] + 101
        print(df[var].min())
        print(df[var].max())

def check_values(df):
    for var in VARIABLEN:
        if df[var].min() < 1:
            raise ValueError(f"Ungültiger Wert in {var}")
        if df[var].max() > 201:
            raise ValueError(f"Ungültiger Wert in {var}")

def box_cox_transform(df):
    lambdas = {}

    for var in VARIABLEN:
        if df[var].nunique() < 2:
            lambdas[var] = None
            continue
        mask = df[var].notna()
        df.loc[mask, var], lambdas[var] = stats.boxcox(df.loc[mask, var])

    return lambdas


def main():
    OUTPUT_ORDNER.mkdir(parents=True, exist_ok=True)
    all_lambdas = {}

    for file in INPUT_ORDNER.glob("*.csv"):
        df = pd.read_csv(file)

        adjust_values(df)
        check_values(df)
        lambdas = box_cox_transform(df)

        # Lambda-Werte des Patienten speichern
        all_lambdas[file.name] = lambdas

        # Transformierte Daten speichern
        output_path = OUTPUT_ORDNER / file.name
        df.to_csv(output_path, index=False)

        # Transformationsparameter aller Patienten speichern
        with open(OUTPUT_ORDNER / "lambdas.json", "w") as f:
            json.dump({
                "shift": 101,
                "patients": all_lambdas
            }, f, indent=4)

        print(f"Datei verarbeitet: {file.name}")

    print(f"\nFertig: Dateien gespeichert in '{OUTPUT_ORDNER}'.")

if __name__ == "__main__":
    main()