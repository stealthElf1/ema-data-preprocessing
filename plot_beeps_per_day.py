"""
Zeichnet pro Datensatz ein Balkendiagramm: ausgefüllte Beeps pro Tag (0–3).

- x-Achse: Kalendertage (Datum), fehlende Tage sind als Lücke sichtbar
- rote senkrechte Linie: Ende der 5. Woche (ab erstem Tag mit Eingaben)
- optional blaue gestrichelte Linie: von baseline_detection.py erkannter
  Wechsel BL -> TR (SHOW_BL_TR_LINE)

Ein PNG pro Datei in OUTPUT_FOLDER. baseline_detection.py muss im
selben Ordner liegen.
"""

import contextlib
import glob
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_detection as bd  # noqa: E402


INPUT_FOLDER = r"Output/EMA_DATA_54_PATIENTS_trimmed/erstüberprüfung"
OUTPUT_FOLDER = r"Output/plots_beeps_per_day"
SEPERATOR = ","

WEEK5_DAYS = 35
SHOW_BL_TR_LINE = True


def plot_file(path):
    name = os.path.splitext(os.path.basename(path))[0]
    try:
        df = pd.read_csv(path, sep=SEPERATOR, dtype=str).dropna(how="all")
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        print(f"{name}: übersprungen (leer/nicht lesbar)")
        return False
    if df.empty or not {"datetime", "day_id"} <= set(df.columns):
        print(f"{name}: übersprungen (keine Daten oder Spalten fehlen)")
        return False

    df["datetime"] = pd.to_datetime(df["datetime"])
    df["day_id"] = pd.to_numeric(df["day_id"], errors="coerce")
    df = df.dropna(subset=["day_id", "datetime"])

    with contextlib.redirect_stdout(io.StringIO()):
        counts, _, _ = bd.beeps_per_day(df)
        result = bd.analyse_patient(name, df) if SHOW_BL_TR_LINE else {}
    answered = counts.dropna()
    if answered.empty:
        print(f"{name}: übersprungen (keine ausgefüllten Beeps)")
        return False

    first = int(answered.index.min())
    counts = counts.loc[first:].fillna(0)

    # day_id -> Datum
    to_date = bd.day_dates(df)
    dates = pd.to_datetime([to_date(d) for d in counts.index], format="%d.%m.%Y")

    fig, ax = plt.subplots(figsize=(max(8, len(counts) * 0.12), 3.6))
    ax.bar(dates, counts.values, width=0.85, color="#4a6fa5")

    week5 = pd.to_datetime(to_date(first + WEEK5_DAYS), format="%d.%m.%Y")
    ax.axvline(week5 - pd.Timedelta(hours=12), color="red", linewidth=2,
               label=f"Ende 5. Woche ({(week5 - pd.Timedelta(days=1)).strftime('%d.%m.%Y')})")

    tr = result.get("first_tr_day_id") if result else None
    if tr is not None:
        tr_date = pd.to_datetime(to_date(tr), format="%d.%m.%Y")
        ax.axvline(tr_date - pd.Timedelta(hours=12), color="#1f77b4",
                   linestyle="--", linewidth=1.2,
                   label=f"erkannter Wechsel BL→TR ({tr_date.strftime('%d.%m.%Y')})")

    ax.set_ylim(0, 3.3)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_ylabel("ausgefüllte Beeps")
    ax.set_title(name)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%y"))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=5, maxticks=15))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()

    out = os.path.join(OUTPUT_FOLDER, f"{name}.png")
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"{name}: {out}")
    return True


def main():
    files = sorted(f for f in glob.glob(os.path.join(INPUT_FOLDER, "*.csv"))
                   if not os.path.basename(f).startswith("_"))
    if not files:
        raise SystemExit(f"Keine CSV-Dateien in {INPUT_FOLDER} gefunden.")
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    done = sum(plot_file(p) for p in files)
    print(f"\n{done} von {len(files)} Grafiken gespeichert in {OUTPUT_FOLDER}/")


if __name__ == "__main__":
    main()
