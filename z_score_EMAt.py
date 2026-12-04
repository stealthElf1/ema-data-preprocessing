"""
Z-standardisiert die EMA-Spalten jeder Patienten-CSV einzeln.
Alle anderen Spalten bleiben unverändert.
"""

from pathlib import Path
import pandas as pd

INPUT_DIR = Path('Output/Splitted_and_cleansed')            # Ordner mit den Patienten-CSVs
OUTPUT_DIR = Path('Output/standardized')  # Zielordner
EMA_COLS = ['Situation', 'Emotion', 'Physiology', 'Cognition',
            'Behavior', 'Attention', 'Motivation']

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
params = []

for f in sorted(INPUT_DIR.glob('*.csv')):
    df = pd.read_csv(f)
    mean = df[EMA_COLS].mean()
    std = df[EMA_COLS].std().replace(0, 1)   # konstante Variablen nicht durch 0 teilen
    df[EMA_COLS] = (df[EMA_COLS] - mean) / std
    df.to_csv(OUTPUT_DIR / f.name, index=False)
    params.append(pd.DataFrame({'file': f.name, 'mean': mean, 'std': std}).rename_axis('variable').reset_index())
    print(f'{f.name} fertig')

pd.concat(params).to_csv(OUTPUT_DIR / 'scaling_params.csv', index=False)