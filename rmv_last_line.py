"""
Removes last line of a .csv file if empty.
"""


from pathlib import Path

ORDNER = Path("Output") / "standardized"

def main():
    countDateien = 0  # Anzahl der Dateien
    countChanged = 0  # Anzahl geänderter Dateien

    for datei in ORDNER.glob("*.csv"):
        countDateien += 1
        text = datei.read_text()
        bereinigt = text.rstrip("\n")

        if text != bereinigt:
            datei.write_text(bereinigt)
            countChanged += 1

    print(f"Anzahl an gefundenen .csv Dateien: {countDateien}")
    print(f"Anzahl an überschriebenen .csv Dateien: {countChanged}")


if __name__ == "__main__":
    main()