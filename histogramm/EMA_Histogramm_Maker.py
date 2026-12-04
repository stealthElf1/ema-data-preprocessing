import sys
import pandas as pd
import matplotlib.pyplot as plt

datei = sys.argv[1]  # Aufruf: python histogramme_simpel.py daten.xlsx
df = pd.read_csv(datei)
df["datetime"] = pd.to_datetime(df["datetime"])

spalten = ["Situation", "Emotion", "Physiology", "Cognition", "Behavior", "Attention", "Motivation"]

fig, axs = plt.subplots(2, 7, figsize=(26, 8))  # oben Histogramme, unten Zeitverlauf

for i, name in enumerate(spalten):
    farbe = f"C{i}"  # jede Variable bekommt eine eigene Farbe
    axs[0, i].hist(df[name], bins=range(-100, 101, 10), color=farbe, edgecolor="white")
    axs[0, i].set_title(name)
    axs[1, i].plot(df["datetime"], df[name], "o-", color=farbe)
    axs[1, i].set_ylim(-105, 105)
    axs[1, i].tick_params(axis="x", rotation=45)

fig.tight_layout()
fig.savefig(datei.rsplit(".", 1)[0] + "_plot.png", dpi=150)