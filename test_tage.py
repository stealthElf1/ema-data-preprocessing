from pathlib import Path
import pandas as pd

ORDNER = Path("Output") / "Splitted_and_cleansed"




def main():
    for datei in sorted(ORDNER.glob("*.csv")):
        alias = datei.stem
        df = pd.read_csv(datei)

        df["datum"] = pd.to_datetime(df["datetime"]).dt.normalize()

        if df["datum"].dropna().empty:
            print(f"{alias}: Keine gültigen Datumswerte")
            continue

        erster_tag = df["datum"].min()
        letzter_tag = df["datum"].max()

        alle_tage = pd.date_range(erster_tag, letzter_tag, freq="D")

        eintraege = df.groupby("datum").size()
        eintraege = eintraege.reindex(alle_tage, fill_value=0)

        fehlende_tage = eintraege[eintraege == 0]
        unvollstaendige_tage = eintraege[
            (eintraege > 0) & (eintraege < 3)
        ]

        if not fehlende_tage.empty or not unvollstaendige_tage.empty:
            print(f"\nAlias: {alias}")
            print(f"Fehlende Tage: {len(fehlende_tage)}")
            print(f"Unvollständige Tage: {len(unvollstaendige_tage)}")
            print("-" * 40)


if __name__ == "__main__":
    main()