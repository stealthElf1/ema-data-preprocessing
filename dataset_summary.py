
"""
Übersicht pro Datensatz: eine Zeile pro CSV-Datei im Ordner.

Spalten:
- rows / rows_filled / fill_pct: alle Zeilen / Zeilen mit EMA-Daten / Anteil in %
- baseline_rows / baseline_rows_filled: dasselbe nur für die Baseline
- baseline_days: Länge der Baseline in Tagen
- baseline_beeps_filled: ausgefüllte Beeps in der Baseline (max. 3 pro Tag)
- dev_week5_days: Abstand des Baseline-Endes zur 5-Wochen-Marke (+ = länger)

Es werden nur Patienten berücksichtigt, die beide Kriterien erfüllen:
- mindestens MIN_BEEPS_SHOW ausgefüllte Baseline-Beeps
- mindestens FILL_PCT_TARGET Prozent ausgefüllte Zeilen

Der Filter gilt für die Konsolentabelle, die CSV-Datei und die
abschließende statistische Auswertung.

Die Baseline-Grenze wird mit baseline_detection.py bestimmt (muss im selben
Ordner liegen). Sind die Dateien schon auf die Baseline gekürzt, setze
FILES_ARE_BASELINE_ONLY = True.
"""

import contextlib
import glob
import io
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_detection as bd  # noqa: E402


INPUT_FOLDER = r"Output/EMA_DATA_54_PATIENTS_trimmed/erstüberprüfung"
# INPUT_FOLDER = r"Output/NECTAR_Splitted_and_cleansed"

OUTPUT_FILE = r"Output/dataset_summary_shortend.csv"
SEPERATOR = ","

FILES_ARE_BASELINE_ONLY = True
WEEK5_DAYS = 35

# Filterkriterien
MIN_BEEPS_SHOW = 50
FILL_PCT_TARGET = 65


def filled_rows(df):
    cols = [c for c in bd.MEASUREMENTS if c in df.columns]

    if not cols:
        raise SystemExit(
            "Keine Messwert-Spalten gefunden (MEASUREMENTS prüfen)."
        )

    return df[cols].apply(bd.is_value).any(axis=1)


def summarise(name, df):
    df = df.copy()

    df["datetime"] = pd.to_datetime(df["datetime"])
    df["day_id"] = pd.to_numeric(df["day_id"], errors="coerce")

    df = df.dropna(subset=["day_id", "datetime"])
    df["day_id"] = df["day_id"].astype(int)

    df["_filled"] = filled_rows(df).to_numpy()

    answered_days = set(df.loc[df["_filled"], "day_id"])

    if not answered_days:
        return {
            "file": name,
            "rows": len(df),
            "note": "keine ausgefüllten Zeilen"
        }

    first = min(answered_days)
    last = max(answered_days)

    if FILES_ARE_BASELINE_ONLY:
        baseline_end, confidence = last, ""

    else:
        with contextlib.redirect_stdout(io.StringIO()):
            r = bd.analyse_patient(name, df)

        baseline_end = r.get("last_bl_day_id")
        confidence = r.get("confidence", "")

        if baseline_end is None:
            baseline_end = last

    baseline = df[
        (df["day_id"] >= first) &
        (df["day_id"] <= baseline_end)
    ]

    baseline_beeps = (
        baseline[baseline["_filled"]]
        .drop_duplicates("datetime")
        .groupby("day_id")
        .size()
        .clip(upper=3)
        .sum()
    )

    baseline_days = baseline_end - first + 1

    return {
        "file": name,
        "rows": len(df),
        "rows_filled": int(df["_filled"].sum()),
        "fill_pct": round(100 * df["_filled"].mean(), 1),
        "baseline_rows": len(baseline),
        "baseline_rows_filled": int(baseline["_filled"].sum()),
        "baseline_days": baseline_days,
        "baseline_beeps_filled": int(baseline_beeps),
        "dev_week5_days": baseline_days - WEEK5_DAYS,
        "baseline_confidence": confidence,
        "note": "",
    }


def print_extreme(label, ok, col, value):
    """Alle Patienten mit diesem Extremwert ausgeben."""

    for _, r in ok[ok[col] == value].iterrows():

        days = r["baseline_days"]
        beeps = r["baseline_beeps_filled"]
        pct = r["fill_pct"]
        name = r["file"]

        if col == "baseline_days":
            print(
                f"{label}: {days} Tage "
                f"(gehört zu ({name}): {beeps} Beeps, "
                f"{pct:.1f} % ausgefüllt)"
            )

        elif col == "baseline_beeps_filled":
            print(
                f"{label}: {beeps} Beeps "
                f"(gehört zu ({name}): {days} Tage, "
                f"{pct:.1f} % ausgefüllt)"
            )

        elif col == "fill_pct":
            print(
                f"{label}: {pct:.1f} % "
                f"(gehört zu ({name}): {days} Tage, "
                f"{beeps} Beeps)"
            )


def main():

    files = sorted(
        f for f in glob.glob(os.path.join(INPUT_FOLDER, "*.csv"))
        if not os.path.basename(f).startswith("_")
    )

    if not files:
        raise SystemExit(
            f"Keine CSV-Dateien in {INPUT_FOLDER} gefunden."
        )

    rows = []

    for path in files:

        name = os.path.splitext(os.path.basename(path))[0]

        try:
            df = pd.read_csv(
                path,
                sep=SEPERATOR,
                dtype=str
            ).dropna(how="all")

        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            rows.append({
                "file": name,
                "note": "leer/nicht lesbar"
            })
            continue

        if (
            df.empty
            or "day_id" not in df.columns
            or "datetime" not in df.columns
        ):
            rows.append({
                "file": name,
                "note": "keine Daten oder Spalten fehlen"
            })
            continue

        rows.append(summarise(name, df))

    table = pd.DataFrame(rows)

    for c in [
        "rows",
        "rows_filled",
        "baseline_rows",
        "baseline_rows_filled",
        "baseline_days",
        "baseline_beeps_filled",
        "dev_week5_days"
    ]:
        if c in table:
            table[c] = table[c].astype("Int64")

    table["note"] = table["note"].fillna("")

    # Nur erfolgreich ausgewertete Datensätze
    valid = table[table["note"] == ""].copy()

    # Filter: mindestens 50 Beeps UND mindestens 65 % ausgefüllt
    if len(valid):

        beeps_ok = (
            valid["baseline_beeps_filled"] >= MIN_BEEPS_SHOW
        )

        # Ungerundete Ausfüllquote für den Filter verwenden
        pct_ok = (
            valid["rows_filled"] * 100
            >= FILL_PCT_TARGET * valid["rows"]
        )

        shown = valid[beeps_ok & pct_ok].copy()

    else:
        shown = valid.copy()

    # Gefilterte Tabelle in der Konsole ausgeben
    show = [
        "file",
        "fill_pct",
        "baseline_days",
        "baseline_beeps_filled",
        "dev_week5_days",
        "note"
    ]

    pd.set_option("display.width", 200)

    if len(shown):
        print(
            shown[[c for c in show if c in shown]]
            .to_string(index=False)
        )

    else:
        print(
            f"Kein Datensatz mit mindestens {MIN_BEEPS_SHOW} Beeps "
            f"und mindestens {FILL_PCT_TARGET} % Ausfüllquote."
        )

    # Übersicht über die Filterung
    print("\n--- Filterübersicht ---")

    print(f"Datensätze insgesamt: {len(table)}")
    print(f"Erfolgreich eingelesen und ausgewertet: {len(valid)}")
    print(f"Nicht auswertbare Datensätze: {len(table) - len(valid)}")

    if len(valid):
        print(
            f"Mindestens {MIN_BEEPS_SHOW} Beeps: "
            f"{int(beeps_ok.sum())} von {len(valid)}"
        )

        print(
            f"Mindestens {FILL_PCT_TARGET} % ausgefüllt: "
            f"{int(pct_ok.sum())} von {len(valid)}"
        )

    print(f"Beide Kriterien erfüllt: {len(shown)} von {len(valid)}")
    print(f"Durch Filter ausgeschlossen: {len(valid) - len(shown)}")

    # Statistische Auswertung ausschließlich gefilterter Datensätze
    ok = shown.copy()

    print("\n--- Auswertung der gefilterten Datensätze ---")
    print(f"{len(ok)} Datensätze berücksichtigt.")

    if len(ok):

        print(
            f"Baseline-Länge: Median "
            f"{ok['baseline_days'].median():.0f} Tage, "
            f"innerhalb ±7 Tage der 5-Wochen-Marke: "
            f"{int((ok['dev_week5_days'].abs() <= 7).sum())} "
            f"von {len(ok)}"
        )

        print()

        print_extreme(
            "Kürzeste Zeitspanne",
            ok,
            "baseline_days",
            ok["baseline_days"].min()
        )

        print_extreme(
            "Längste Zeitspanne",
            ok,
            "baseline_days",
            ok["baseline_days"].max()
        )

        print_extreme(
            "Wenigste Beeps",
            ok,
            "baseline_beeps_filled",
            ok["baseline_beeps_filled"].min()
        )

        print_extreme(
            "Meiste Beeps",
            ok,
            "baseline_beeps_filled",
            ok["baseline_beeps_filled"].max()
        )

        print_extreme(
            "Kleinster Füllgrad",
            ok,
            "fill_pct",
            ok["fill_pct"].min()
        )

        print_extreme(
            "Höchster Füllgrad",
            ok,
            "fill_pct",
            ok["fill_pct"].max()
        )

        print()

    # Nur gefilterte Datensätze als CSV speichern
    os.makedirs(
        os.path.dirname(OUTPUT_FILE) or ".",
        exist_ok=True
    )

    shown.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Gespeichert: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
