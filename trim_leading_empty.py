"""
Entfernt pro Patient die leeren Zeilen am Anfang, bis die Daten wirklich beginnen.

Beispiel:
    leer, leer, ausgefüllt, leer x5, ausgefüllt, ausgefüllt, ...
    -> alles vor dem zweiten Block "ausgefüllt" wird gelöscht.

Regel:
- Eine Zeile ist leer, wenn alle MEASUREMENTS leer sind.
- Der Start ist der erste ausgefüllte Eintrag, ab dem mindestens
  MIN_FILLED_ROWS ausgefüllte Zeilen folgen, ohne dass dazwischen
  MIN_EMPTY_RUN oder mehr leere Zeilen am Stück liegen.
- Einzelne Ausreißer vor einem langen Leerblock werden so mit gelöscht.
- Leere Zeilen MITTEN in den Daten bleiben erhalten.
- KEEP_WHOLE_START_DAY: Der Starttag bleibt vollständig (wichtig bei
  bereinigten Daten mit genau 3 Beeps pro Tag).

Eingabedateien werden nicht überschrieben, Ausgabe in OUTPUT_FOLDER.
"""

import glob
import os

import pandas as pd


INPUT_FOLDER = r"Output/EMA_DATA_54_PATIENTS_splitted_and_cleansed.csv"
OUTPUT_FOLDER = r"Output/EMA_DATA_54_PATIENTS_trimmed.csv"
SEPERATOR = ","

MEASUREMENTS = [
    "Situation", "Emotion", "Physiology", "Cognition",
    "Behavior", "Attention", "Motivation",
]

MIN_EMPTY_RUN = 5         # so viele leere Zeilen am Stück trennen Ausreißer ab
MIN_FILLED_ROWS = 3       # so viele ausgefüllte Zeilen bestätigen den Start
KEEP_WHOLE_START_DAY = True


def is_filled(df):
    cols = [c for c in MEASUREMENTS if c in df.columns]
    if not cols:
        raise SystemExit("Keine Messwert-Spalten gefunden (MEASUREMENTS prüfen).")
    vals = df[cols].apply(
        lambda c: c.notna() & ~c.astype(str).str.strip().str.lower()
        .isin(["", "nan", "none", "null", "na", "<na>"]))
    return vals.any(axis=1).to_numpy()


def find_start(filled):
    """Index der ersten Zeile, ab der die Daten wirklich beginnen."""
    start, count, empty_run = None, 0, 0
    for i, f in enumerate(filled):
        if f:
            if start is None:
                start, count = i, 0
            count += 1
            empty_run = 0
            if count >= MIN_FILLED_ROWS:
                return start
        else:
            empty_run += 1
            if start is not None and empty_run >= MIN_EMPTY_RUN:
                start = None          # Ausreißer verwerfen
    return start                      # wenige Einträge insgesamt: ab erstem Block


def main():
    files = sorted(glob.glob(os.path.join(INPUT_FOLDER, "*.csv")))
    if not files:
        raise SystemExit(f"Keine CSV-Dateien in {INPUT_FOLDER} gefunden.")
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)

    report = []
    for path in files:
        df = pd.read_csv(path, sep=SEPERATOR, dtype=str).dropna(how="all")
        name = os.path.basename(path)
        df["_dt"] = pd.to_datetime(df["datetime"])
        df = df.sort_values("_dt", kind="stable").reset_index(drop=True)

        filled = is_filled(df)
        start = find_start(filled)

        if start is None:
            print(f"{name}: keine ausgefüllten Zeilen, Datei übersprungen")
            report.append({"file": name, "rows_before": len(df),
                           "rows_removed": len(df), "note": "komplett leer"})
            continue

        if KEEP_WHOLE_START_DAY and "day_id" in df.columns:
            start_day = df.loc[start, "day_id"]
            start = int(df.index[df["day_id"] == start_day].min())

        removed = df.iloc[:start]
        kept = df.iloc[start:].drop(columns="_dt")
        filled_removed = int(filled[:start].sum())
        days_removed = (removed["day_id"].nunique()
                        if "day_id" in df.columns else None)

        kept.to_csv(os.path.join(OUTPUT_FOLDER, name), sep=SEPERATOR, index=False)

        start_info = (f"Start: {df.loc[start, 'datetime']}"
                      + (f" (day_id {df.loc[start, 'day_id']})"
                         if "day_id" in df.columns else ""))
        print(f"{name}: {start} Zeilen entfernt"
              + (f", {days_removed} Tage" if days_removed is not None else "")
              + (f", davon {filled_removed} ausgefüllte Ausreißer"
                 if filled_removed else "")
              + f"  | {start_info}")
        report.append({
            "file": name,
            "rows_before": len(df),
            "rows_removed": start,
            "days_removed": days_removed,
            "filled_rows_removed": filled_removed,
            "start_datetime": df.loc[start, "datetime"],
            "start_day_id": df.loc[start, "day_id"] if "day_id" in df.columns else None,
            "note": "",
        })

    rep = pd.DataFrame(report)
    rep.to_csv(os.path.join(OUTPUT_FOLDER, "_trim_report.csv"), index=False)
    changed = int((rep["rows_removed"] > 0).sum())
    print(f"\n{changed} von {len(rep)} Dateien gekürzt, "
          f"insgesamt {int(rep['rows_removed'].sum())} Zeilen entfernt.")
    print(f"Ausgabe: {OUTPUT_FOLDER}/  (Bericht: _trim_report.csv)")


if __name__ == "__main__":
    main()
