"""
Schätzt pro Patient, ab welchem Tag die Tracking-Phase beginnt.

Baseline: ca. 3 Beeps pro Tag. Tracking: 1 Beep pro Tag.
Weil Patienten nicht immer alles ausfüllen, gibt es auch in der Baseline
Tage mit 1 oder 2 Beeps. Das Skript sucht deshalb nicht den ersten Tag mit
1 Beep, sondern den Wechsel, der den ganzen Verlauf am besten erklärt.

Vorgehen pro Patient:
1. Identische Zeitstempel entfernen.
2. Pro day_id die beantworteten Beeps zählen (Beeps mit mindestens einem
   Messwert; höchstens 3).
3. Stufenmodell: Für jeden möglichen Wechseltag wird der Verlauf in
   "vorher" und "nachher" geteilt und jeweils durch den Mittelwert ersetzt.
   Gewählt wird der Wechsel mit dem kleinsten quadratischen Fehler.
   Fehlende Tage zählen dabei nicht mit, sie sind also kein Hinweis
   auf Tracking.
4. Zweiter Hinweis: der letzte Tag mit 2 oder mehr Beeps. Im Tracking
   sollte es solche Tage eigentlich nicht geben.
5. Ausfüllquote der Baseline: ausgefüllte Beeps / (3 x Tage im BL-Bereich),
   leere Tage zählen mit, nur lange Lücken (> MAX_GAP_DAYS) nicht.
   Unter MIN_FILL_RATE oder weniger als MIN_FILLED_BEEPS -> ausschließen.
6. Sicherheit:
   hoch    = alles passt
   mittel  = kleine Auffälligkeiten (z. B. einzelner Doppel-Tag im
             Tracking, fehlende Tage genau am Wechsel)
   niedrig = "bitte prüfen": Tracking im Schnitt > 1,5 Beeps/Tag,
             Baseline < 1,8 Beeps/Tag oder kein Wechsel gefunden

Es werden keine Daten verändert. Ausgabe: Konsole + CSV.

Funktioniert mit unbereinigten und bereinigten Daten: gezählt werden nur
Beeps mit Messwerten, aufgefüllte leere Beeps zählen also nicht.
"""

import glob
import os

import pandas as pd


# Entweder ein Ordner mit einer CSV pro Patient oder eine einzelne CSV
# mit Spalte "alias".
INPUT_PATH = r"Output/NECTAR_Splitted_and_cleansed"
SEPERATOR = ","
OUTPUT_FILE = r"Output/bl_recommendation_nectar.csv"

MEASUREMENTS = [
    "Situation", "Emotion", "Physiology", "Cognition",
    "Behavior", "Attention", "Motivation",
]

# Geplante Baseline-Länge laut Protokoll: 5 Wochen. Ausnahmen sind möglich.
# - Spalten zeigen, wann die 5. Woche vorbei ist und ob die Vorhersage
#   innerhalb von EXPECTED_TOLERANCE Tagen dazu passt (Häkchen).
# - PRIOR_WEIGHT: weiches Vorwissen. Jeder Kandidat bekommt eine kleine
#   Strafe für den Abstand zum 5-Wochen-Punkt (quadratisch in Wochen).
#   Bei fast gleich guten Kandidaten gewinnt so der protokollnahe; klare
#   Daten setzen sich trotzdem durch. 0 = ausschalten.
EXPECTED_BL_DAYS = 35   # None = kein Vorwissen, keine 5-Wochen-Spalten
EXPECTED_TOLERANCE = 7
PRIOR_WEIGHT = 0.3

MIN_PHASE_DAYS = 3        # Mindestanzahl beobachteter Tage je Phase
# "bitte prüfen" nur bei echten Problemen:
MAX_MEAN_TR = 1.5   # Tracking im Schnitt darüber -> prüfen
MIN_MEAN_BL = 1.8   # Baseline im Schnitt darunter -> prüfen
# Nur Hinweis (Sicherheit "mittel"), kein "bitte prüfen":
AMBIGUITY_MARGIN = 0.10   # anderer Wechsel mit <= 10 % mehr Fehler ...
MAX_DISAGREEMENT = 3      # ... und mehr als 3 Tage entfernt

# Ausschluss-Filter für die Baseline (nur vorhandene Tage/Zeilen zählen,
# lange Lücken werden komplett ignoriert):
MIN_FILL_RATE = 0.5       # Anteil ausgefüllter Beeps an 3 pro vorhandenem Tag
MIN_FILLED_BEEPS = 40     # Mindestanzahl ausgefüllter Beeps in der Baseline
FILL_BASIS = "beeps"      # "beeps": Beep zählt, sobald 1 Item ausgefüllt ist
                          # "items": jedes einzelne Item zählt
MAX_GAP_DAYS = 3          # Lücken bis zu dieser Länge zählen als fehlend,
                          # längere werden aus der Quote herausgenommen

SHOW_PATTERN = True       # Beep-Muster pro Tag ausgeben


def is_value(series):
    return series.notna() & ~series.astype(str).str.strip().str.lower().isin(
        ["", "nan", "none", "null", "na", "<na>"])


def day_dates(df):
    """Kalenderdatum pro day_id (Versatz aus Einträgen ab 05:00 Uhr)."""
    normal = df[df["datetime"].dt.hour >= 5]
    if normal.empty:
        normal = df
    offset = (
        normal["datetime"].dt.normalize()
        - pd.to_timedelta(normal["day_id"], unit="D")
    ).mode().iloc[0]
    offset = pd.Timestamp(offset)
    return lambda d: (offset + pd.Timedelta(days=int(d))).strftime("%d.%m.%Y")


def beeps_per_day(df):
    cols = [c for c in MEASUREMENTS if c in df.columns]
    df = df.copy()
    if cols:
        df["_n"] = df[cols].apply(is_value).sum(axis=1)
    else:
        print("  ACHTUNG: keine Messwert-Spalten gefunden (MEASUREMENTS), "
              "jede Zeile zählt als ausgefüllt.")
        df["_n"] = 1
    # identische Zeitstempel: vollständigsten Eintrag behalten
    df = (df.sort_values("_n", ascending=False)
            .drop_duplicates("datetime")
            .sort_values("datetime"))
    answered = df[df["_n"] > 0].groupby("day_id").size().clip(upper=3)
    all_days = range(int(df["day_id"].min()), int(df["day_id"].max()) + 1)
    # ausgefüllte Items pro Tag (die 3 vollständigsten Beeps des Tages)
    items = (df.sort_values("_n", ascending=False).groupby("day_id").head(3)
               .groupby("day_id")["_n"].sum())
    n_items = max(len(cols), 1)
    return (answered.reindex(all_days),   # NaN = kein beantworteter Beep
            items.reindex(all_days).fillna(0), n_items)


def sse(values):
    return float(((values - values.mean()) ** 2).sum()) if len(values) else 0.0


def analyse_patient(alias, df):
    to_date = day_dates(df)
    counts, items, n_items = beeps_per_day(df)
    obs = counts.dropna()
    ids = list(obs.index)
    x = obs.values.astype(float)

    counts = counts.loc[ids[0]:] if ids else counts
    result = {"alias": alias, "observed_days": len(ids),
              "first_day_id": ids[0] if ids else None}

    # Stufenmodell: k = Index des ersten Tracking-Tags unter den
    # beobachteten Tagen
    expected_first = (ids[0] + EXPECTED_BL_DAYS
                      if ids and EXPECTED_BL_DAYS is not None else None)

    def penalty(day_id):
        if expected_first is None:
            return 0.0
        return PRIOR_WEIGHT * ((day_id - expected_first) / 7) ** 2

    best, best_raw = None, None
    candidates = []
    for k in range(MIN_PHASE_DAYS, len(x) - MIN_PHASE_DAYS + 1):
        before, after = pd.Series(x[:k]), pd.Series(x[k:])
        if before.mean() <= after.mean():
            continue
        raw = sse(before) + sse(after)
        err = raw + penalty(ids[k])
        candidates.append((k, err))
        if best is None or err < best[1]:
            best = (k, err, before.mean(), after.mean())
        if best_raw is None or raw < best_raw[1]:
            best_raw = (k, raw)

    hints, serious = [], []
    if best is None:
        result.update(recommendation="kein Wechsel erkennbar",
                      first_tr_day_id=None, first_tr_date=None,
                      confidence="niedrig", check=True,
                      reason="kein Abfall der Beeps pro Tag gefunden; "
                             "Ausfüllquote über alle Tage berechnet")
        result.update(fill_filter(counts, items, n_items, None))
        print_patient(alias, result, counts, None, to_date)
        return result

    k, err, m_before, m_after = best
    last_base, first_track = ids[k - 1], ids[k]

    # zweiter Hinweis: letzter Tag mit >= 2 Beeps
    multi = obs[obs >= 2]
    last_multi = int(multi.index.max()) if len(multi) else None

    # Tage, die nicht zum Modell passen
    base_vals = obs.loc[:last_base]
    track_vals = obs.loc[first_track:]
    single_in_base = int((base_vals <= 1).sum())
    multi_in_track = int((track_vals >= 2).sum())
    base_len = last_base - ids[0] + 1

    # Gibt es einen fast gleich guten Wechsel weiter weg?
    rivals = [ids[c] for c, e in candidates
              if e <= err * (1 + AMBIGUITY_MARGIN) + 1e-9
              and abs(ids[c] - first_track) > MAX_DISAGREEMENT]
    if rivals:
        where = (str(rivals[0]) if min(rivals) == max(rivals)
                 else f"{min(rivals)}–{max(rivals)}")
        hints.append(f"Wechsel wäre fast genauso gut bei day_id {where}")
    # 5-Wochen-Punkt
    deviation = (first_track - expected_first
                 if expected_first is not None else None)
    matches = deviation is not None and abs(deviation) <= EXPECTED_TOLERANCE
    raw_first = ids[best_raw[0]]
    if abs(raw_first - first_track) > MAX_DISAGREEMENT:
        hints.append(f"ohne 5-Wochen-Vorwissen wäre es day_id {raw_first}")

    # Tracking: mind. 1 Beep, freiwillig mehr. Hoher Schnitt ist nur
    # verdächtig, wenn der Wechsel auch nicht zum 5-Wochen-Punkt passt.
    if m_after > MAX_MEAN_TR:
        (hints if matches else serious).append(
            f"nachher noch {m_after:.1f} Beeps/Tag")
    if m_before < MIN_MEAN_BL:
        serious.append(f"vorher nur {m_before:.1f} Beeps/Tag")
    gap = first_track - last_base - 1
    if gap > 1:
        hints.append(f"{gap} fehlende Tage direkt am "
                     f"Wechsel, genauer Tag liegt zwischen day_id "
                     f"{last_base + 1} und {first_track}")

    confidence = "niedrig" if serious else ("mittel" if hints else "hoch")
    reasons = serious + hints

    result.update(
        recommendation=f"Tracking ab day_id {first_track}",
        first_tr_day_id=first_track,
        first_tr_date=to_date(first_track),
        last_bl_day_id=last_base,
        last_bl_date=to_date(last_base),
        bl_days=base_len,
        week5_end_day_id=(expected_first - 1 if expected_first else None),
        week5_end_date=(to_date(expected_first - 1) if expected_first else None),
        deviation_from_week5_days=deviation,
        matches_week5="✓" if matches else "",
        last_day_with_2plus_beeps=last_multi,
        mean_beeps_bl=round(m_before, 2),
        mean_beeps_tr=round(m_after, 2),
        single_beep_days_in_bl=single_in_base,
        multi_beep_days_in_tr=multi_in_track,
        confidence=confidence,
        check=bool(serious),
        reason="; ".join(reasons),
    )
    result.update(fill_filter(counts, items, n_items, last_base))
    print_patient(alias, result, counts, first_track, to_date)
    return result


def fill_filter(counts, items, n_items, last_base):
    """Ausfüllquote der Baseline.

    Nenner: 3 Beeps für jeden Tag im BL-Bereich. Tage ohne beantworteten
    Beep zählen als fehlend (0 von 3). Nur lange Lücken (mehr als
    MAX_GAP_DAYS fehlende Tage am Stück) werden komplett ignoriert.
    Das gilt gleich für bereinigte und unbereinigte Daten.

    Zusätzlich die Item-Quote: ausgefüllte Einzelwerte / (3 x Items x Tage),
    damit halb ausgefüllte Fragebögen sichtbar werden.
    """
    rng = counts if last_base is None else counts.loc[:last_base]
    missing = rng.isna().to_numpy()
    keep = ~missing
    i = 0
    while i < len(missing):           # kurze Lücken zählen, lange nicht
        if missing[i]:
            j = i
            while j < len(missing) and missing[j]:
                j += 1
            if j - i <= MAX_GAP_DAYS:
                keep[i:j] = True
            i = j
        else:
            i += 1
    days = list(rng.index[keep])
    long_gap_days = int((~keep).sum())
    expected = 3 * len(days)
    filled = int(rng.loc[days].fillna(0).sum())
    rate = filled / expected if expected else 0.0
    item_rate = (float(items.reindex(days).fillna(0).sum())
                 / (expected * n_items) if expected else 0.0)
    why = []
    check_rate = item_rate if FILL_BASIS == "items" else rate
    if check_rate < MIN_FILL_RATE:
        why.append(f"{'Item-' if FILL_BASIS == 'items' else ''}Quote "
                   f"{check_rate:.0%} < {MIN_FILL_RATE:.0%}")
    if filled < MIN_FILLED_BEEPS:
        why.append(f"{filled} ausgefüllte Beeps < {MIN_FILLED_BEEPS}")
    return {
        "bl_days_counted": len(days),
        "bl_days_empty": int(rng.loc[days].isna().sum()),
        "bl_days_long_gaps": long_gap_days,
        "bl_beeps_expected": expected,
        "bl_beeps_filled": filled,
        "bl_fill_pct": round(100 * rate, 1),
        "bl_item_fill_pct": round(100 * item_rate, 1),
        "decision": "ausschließen" if why else "behalten",
        "exclude_reason": "; ".join(why),
    }


def print_patient(alias, r, counts, first_track, to_date):
    flag = "   >>> BITTE PRÜFEN" if r["check"] else ""
    print(f"\n{alias}: {r['recommendation']}"
          + (f" ({r['first_tr_date']})" if first_track else "")
          + f"  | Sicherheit: {r['confidence']}{flag}")
    excl = f"  -> AUSSCHLIESSEN ({r['exclude_reason']})" \
        if r["decision"] == "ausschließen" else "  -> behalten"
    print(f"  Ausfüllquote Baseline: {r['bl_beeps_filled']} von "
          f"{r['bl_beeps_expected']} Beeps ({r['bl_fill_pct']} %) "
          f"an {r['bl_days_counted']} Tagen, davon {r['bl_days_empty']} ganz leer"
          f" | Items: {r['bl_item_fill_pct']} %"
          f" | lange Lücken ignoriert: {r['bl_days_long_gaps']} Tage{excl}")
    if first_track:
        print(f"  Baseline: day_id {r['first_day_id']}–{r['last_bl_day_id']}"
              f" ({r['bl_days']} Tage, Ø {r['mean_beeps_bl']} Beeps/Tag)"
              f"  | Tracking: Ø {r['mean_beeps_tr']} Beeps/Tag")
        if r.get("week5_end_day_id") is not None:
            mark = "  [x] passt" if r["matches_week5"] else "  [ ] passt nicht"
            print(f"  Ende 5. Woche: day_id {r['week5_end_day_id']}"
                  f" ({r['week5_end_date']})  | Abweichung Vorhersage: "
                  f"{r['deviation_from_week5_days']:+d} Tage{mark}")
        print(f"  Letzter Tag mit >=2 Beeps: day_id {r['last_day_with_2plus_beeps']}"
              f"  | Abweichler: {r['single_beep_days_in_bl']} Tage mit 1 Beep"
              f" in Baseline, {r['multi_beep_days_in_tr']} Tage mit >=2 im Tracking")
    if r["reason"]:
        print(f"  Hinweis: {r['reason']}")
    if SHOW_PATTERN:
        chars = []
        for d, v in counts.items():
            if first_track is not None and d == first_track:
                chars.append("|")
            chars.append("." if pd.isna(v) else str(int(v)))
        line = "".join(chars)
        print(f"  Muster ab day_id {counts.index[0]} (Ziffer = Beeps, . = kein Eintrag, | = Wechsel):")
        for i in range(0, len(line), 70):
            print("    " + line[i:i + 70])


def load_patients():
    if os.path.isdir(INPUT_PATH):
        for path in sorted(f for f in glob.glob(os.path.join(INPUT_PATH, "*.csv")) if not os.path.basename(f).startswith("_")):
            try:
                df = pd.read_csv(path, sep=SEPERATOR, dtype=str).dropna(how="all")
            except (pd.errors.EmptyDataError, pd.errors.ParserError) as e:
                print(f"\nÜBERSPRUNGEN (leer/nicht lesbar): {path} ({e})")
                continue
            if df.empty:
                print(f"\nÜBERSPRUNGEN (keine Datenzeilen): {path}")
                continue
            alias = (df["alias"].iloc[0] if "alias" in df.columns
                     else os.path.splitext(os.path.basename(path))[0])
            yield alias, df
    else:
        df = pd.read_csv(INPUT_PATH, sep=SEPERATOR, dtype=str).dropna(how="all")
        for alias, group in df.groupby("alias", sort=True):
            yield alias, group


def main():
    results = []
    for alias, df in load_patients():
        df = df.copy()
        df["datetime"] = pd.to_datetime(df["datetime"])
        df["day_id"] = pd.to_numeric(df["day_id"], errors="coerce")
        df = df.dropna(subset=["day_id", "datetime"])
        if df.empty:
            continue
        results.append(analyse_patient(alias, df))

    table = pd.DataFrame(results)
    print("\n" + "=" * 72)
    print("ÜBERSICHT")
    print("=" * 72)
    show = [c for c in ["alias", "first_tr_day_id", "first_tr_date",
                        "bl_days_counted", "bl_beeps_filled",
                        "bl_fill_pct", "bl_item_fill_pct", "deviation_from_week5_days",
                        "matches_week5", "confidence", "check", "decision"]
            if c in table]
    print(table[show].to_string(index=False))
    n_excl = int((table["decision"] == "ausschließen").sum())
    n_check = int((table["check"] & (table["decision"] == "behalten")).sum())
    print(f"\n{n_excl} von {len(table)} Patienten ausschließen, "
          f"{n_check} der übrigen bitte prüfen.")
    for level, text in [("hoch", "sicher erkannt (Sicherheit hoch)"),
                        ("mittel", "eher sicher (Sicherheit mittel)")]:
        sel = table["confidence"] == level
        kept = int((sel & (table["decision"] == "behalten")).sum())
        print(f"Wechsel {text}: {int(sel.sum())} von {len(table)} Patienten"
              f" (davon {kept} behalten)")

    os.makedirs(os.path.dirname(OUTPUT_FILE) or ".", exist_ok=True)
    table.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    if "matches_week5" in table:
        sel = table["matches_week5"] == "✓"
        kept = int((sel & (table["decision"] == "behalten")).sum())
        print(f"Passt zum 5-Wochen-Punkt (±{EXPECTED_TOLERANCE} Tage): "
              f"{int(sel.sum())} von {len(table)} Patienten (davon {kept} behalten)")
    print(f"Gespeichert: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
