"""
Standardizes EMA data to exactly 3 beeps per included study day.

- Uses day_id to identify actual study days.
- Removes duplicate timestamps and questionnaires submitted
  within a configurable time tolerance.
- Keeps the most complete questionnaire among duplicates.
- Fills gaps of up to MAX_MISSING_DAYS consecutive missing days.
- Leaves longer gaps unchanged.
- Adds missing beeps at 10:00, 13:00 or 19:00.
- Reduces days with more than 3 beeps to 3 entries.
- Preserves missing measurements as empty values.

Output: one cleaned CSV file.
Use it as INPUT_FILE for the alias splitter afterwards.
"""

import os
from collections import defaultdict
from datetime import timedelta
from itertools import combinations, permutations

import pandas as pd


INPUT_FILE = r"Input/NECTAR_6.csv"
SEPERATOR = ","
OUTPUT_FILE = r"Output/NECTAR_6_cleansed.csv"


# Maximum number of consecutive missing days to fill
MAX_MISSING_DAYS = 2

# Time tolerance for identifying duplicate questionnaires
DUPLICATE_TOLERANCE_MINUTES = 15

# Morning, noon and evening
SLOT_HOURS = [10, 13, 19]

COUNTERS = ["day_id", "dummy_var", "day"]

MEASUREMENTS = [
    "Situation",
    "Emotion",
    "Physiology",
    "Cognition",
    "Behavior",
    "Attention",
    "Motivation"
]


def completeness(row):
    """Count available measurements in a questionnaire."""

    return sum(
        str(row.get(c, "")).strip().lower()
        not in ("", "nan", "none", "null", "na")
        for c in MEASUREMENTS
    )


def remove_duplicates(records):
    """Keep the most complete questionnaire within the time tolerance."""

    records = sorted(records, key=lambda r: r["datetime"])

    if not records:
        return []

    tolerance = timedelta(
        minutes=DUPLICATE_TOLERANCE_MINUTES
    )

    groups = []
    current_group = [records[0]]

    for row in records[1:]:

        time_difference = (
            row["datetime"] - current_group[0]["datetime"]
        )

        same_day = (
            row["day_id"] == current_group[0]["day_id"]
        )

        if same_day and (
            time_difference == timedelta(0)
            or time_difference < tolerance
        ):

            current_group.append(row)

        else:

            groups.append(current_group)
            current_group = [row]

    groups.append(current_group)

    # Keep the questionnaire with the most available measurements
    return [
        max(group, key=completeness)
        for group in groups
    ]


def keep_most_spread(rows):
    """Prefer complete questionnaires and large time gaps."""

    rows = sorted(rows, key=lambda r: r["datetime"])

    seconds = [
        (r["datetime"] - rows[0]["datetime"]).total_seconds()
        for r in rows
    ]

    best, best_score = None, None

    for a, b, c in combinations(range(len(rows)), 3):

        gap1 = seconds[b] - seconds[a]
        gap2 = seconds[c] - seconds[b]

        selected = [rows[a], rows[b], rows[c]]

        score = (
            sum(completeness(r) > 0 for r in selected),
            sum(completeness(r) for r in selected),
            min(gap1, gap2),
            gap1 + gap2
        )

        if best_score is None or score > best_score:

            best = (a, b, c)
            best_score = score

    return [rows[i] for i in best]


def empty_slots(hours):
    """Find the best fitting missing time slots."""

    best, best_cost = None, None

    for slots in permutations(SLOT_HOURS, len(hours)):

        cost = sum(
            abs(h - s)
            for h, s in zip(hours, slots)
        )

        if best_cost is None or cost < best_cost:

            best = slots
            best_cost = cost

    return [
        s for s in SLOT_HOURS
        if s not in best
    ]


def process_alias(alias, records):

    original_count = len(records)

    # Remove duplicate and nearly identical timestamps
    records = remove_duplicates(records)

    duplicates_removed = original_count - len(records)

    # Group records by actual study day
    days = defaultdict(list)

    for row in records:

        days[int(row["day_id"])].append(row)

    known = {}

    # Store dates and counters of existing study days
    for day_id, rows in days.items():

        known[day_id] = {
            c: int(rows[0][c])
            for c in COUNTERS
        }

        known[day_id]["date"] = min(
            r["datetime"] for r in rows
        ).normalize()

        known[day_id]["early_only"] = all(
            r["datetime"].hour < 5
            for r in rows
        )

    # Handle questionnaires submitted after midnight
    normal = [
        d for d in known
        if not known[d]["early_only"]
    ]

    for day_id, info in known.items():

        if info["early_only"] and normal:

            ref_id = min(
                normal,
                key=lambda n: abs(n - day_id)
            )

            ref = known[ref_id]

            expected = ref["date"] + timedelta(
                days=day_id - ref_id
            )

            options = [
                info["date"],
                info["date"] - timedelta(days=1)
            ]

            info["date"] = min(
                options,
                key=lambda x: abs(x - expected)
            )

    # Identify existing study days
    existing_days = sorted(days)

    included_days = set(existing_days)

    missing_days_added = 0
    missing_days_skipped = 0
    long_gaps = []

    # Identify gaps between existing study days
    for previous_day, next_day in zip(
        existing_days,
        existing_days[1:]
    ):

        gap = next_day - previous_day - 1

        if gap <= 0:
            continue

        # Fill short gaps completely
        if gap <= MAX_MISSING_DAYS:

            included_days.update(
                range(previous_day + 1, next_day)
            )

            missing_days_added += gap

        # Leave longer gaps unchanged
        else:

            missing_days_skipped += gap

            long_gaps.append(
                (previous_day + 1, next_day - 1, gap)
            )

    result = []

    added_beeps = 0
    removed_beeps = 0

    # Process existing days and added short gaps
    for day_within, current_id in enumerate(
        sorted(included_days),
        start=1
    ):

        earlier = [
            d for d in known
            if d <= current_id
        ]

        ref_id = max(earlier) if earlier else min(known)

        shift = current_id - ref_id

        date = known[ref_id]["date"] + timedelta(
            days=shift
        )

        rows = list(days.get(current_id, []))

        # Remove excessive beeps
        if len(rows) > 3:

            removed_beeps += len(rows) - 3

            rows = keep_most_spread(rows)

        # Add missing beeps
        if len(rows) < 3:

            hours = [
                (r["datetime"] - date).total_seconds() / 3600
                for r in rows
            ]

            for hour in empty_slots(hours):

                # All measurements remain empty
                new_row = {
                    c: "" for c in records[0]
                }

                new_row.update(
                    alias=alias,
                    datetime=date + timedelta(hours=hour)
                )

                rows.append(new_row)

                added_beeps += 1

        # Renumber beeps and included study days
        for i, row in enumerate(
            sorted(rows, key=lambda r: r["datetime"]),
            start=1
        ):

            row["day_within"] = day_within

            row["beep_within"] = i

            row["beep"] = (day_within - 1) * 3 + i

            for c in COUNTERS:

                row[c] = known[ref_id][c] + shift

            result.append(row)

    # Print cleaning statistics
    print(f"\n{alias}:")

    print(f"  Original rows: {original_count}")

    print(
        f"  Duplicate questionnaires removed: "
        f"{duplicates_removed}"
    )

    print(f"  Missing days added: {missing_days_added}")

    print(f"  Missing days skipped: {missing_days_skipped}")

    print(f"  Empty beeps added: {added_beeps}")

    print(f"  Excessive beeps removed: {removed_beeps}")

    print(f"  Final rows: {len(result)}")

    # Report longer gaps
    for start, end, length in long_gaps:

        print(
            f"  Long gap retained: "
            f"day_id {start}-{end} ({length} days)"
        )

    return result


def main():

    df = pd.read_csv(
        INPUT_FILE,
        sep=SEPERATOR,
        dtype=str,
        keep_default_na=False
    )

    # Skip empty rows
    df = df[df["alias"].str.strip() != ""].copy()

    # Convert data types
    df["datetime"] = pd.to_datetime(df["datetime"])

    df["day_within"] = df["day_within"].astype(int)

    df["day_id"] = df["day_id"].astype(int)

    all_rows = []

    # Process each patient separately
    for alias, group in df.groupby("alias", sort=False):

        all_rows += process_alias(
            alias,
            group.to_dict("records")
        )

    result = pd.DataFrame(
        all_rows,
        columns=df.columns
    )

    # Validate that every included day has exactly 3 beeps
    beep_counts = result.groupby(
        ["alias", "day_id"]
    ).size()

    invalid_days = beep_counts[beep_counts != 3]

    if not invalid_days.empty:

        raise ValueError(
            "Some study days do not contain exactly 3 beeps:\n"
            f"{invalid_days}"
        )

    # Check for remaining identical timestamps
    remaining_duplicates = result.duplicated(
        subset=["alias", "datetime"],
        keep=False
    )

    if remaining_duplicates.any():

        print(
            "\nWARNING: Identical timestamps remain:"
        )

        print(
            result.loc[
                remaining_duplicates,
                ["alias", "datetime", "day_id"]
            ]
        )

    # Format timestamps
    result["datetime"] = result["datetime"].dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    # Create output directory
    os.makedirs(
        os.path.dirname(OUTPUT_FILE) or ".",
        exist_ok=True
    )

    # Save cleaned CSV file
    result.to_csv(
        OUTPUT_FILE,
        sep=SEPERATOR,
        index=False
    )

    print("\n" + "=" * 50)

    print(f"Maximum missing days: {MAX_MISSING_DAYS}")

    print(
        f"Duplicate tolerance: "
        f"{DUPLICATE_TOLERANCE_MINUTES} minutes"
    )

    print(f"Original rows: {len(df)}")

    print(f"Final rows: {len(result)}")

    print(f"Remaining identical timestamps: {remaining_duplicates.sum()}")

    print("Validation: Exactly 3 beeps per included study day.")

    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()