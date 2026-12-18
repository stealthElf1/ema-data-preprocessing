from pathlib import Path
import pandas as pd

#ORDNER = Path(".")
ORDNER = Path("Output") / "Splitted_and_cleansed"

def main():
    ergebnisse = []

    print("Working Directory:", Path.cwd())
    print("Absoluter Ordnerpfad:", ORDNER.resolve())
    print("Gefundene Dateien:", len(list(ORDNER.glob("*.csv"))))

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

        gesamt = len(alle_tage)
        vorhanden = (eintraege > 0).sum()
        fehlend = (eintraege == 0).sum()
        unvollstaendig = ((eintraege > 0) & (eintraege < 3)).sum()
        vollstaendig = (eintraege == 3).sum()

        ergebnisse.append({
            "Alias": alias,
            "Tage insgesamt": gesamt,
            "Vorhanden": vorhanden,
            "Fehlend": fehlend,
            "Unvollständig": unvollstaendig,
            "Vollständig": vollstaendig,
            "Vorhanden (%)": round(vorhanden / gesamt * 100, 2),
            "Vollständig (%)": round(vollstaendig / gesamt * 100, 2)
        })

    tabelle = pd.DataFrame(ergebnisse)

    print(tabelle.to_string(index=False))

    ausgabe = ORDNER.parent / "Auswertung_Tage.csv"
    tabelle.to_csv(ausgabe, index=False, sep=";", encoding="utf-8-sig")

    print(f"\nTabelle gespeichert unter: {ausgabe}")

if __name__ == "__main__":
    main()