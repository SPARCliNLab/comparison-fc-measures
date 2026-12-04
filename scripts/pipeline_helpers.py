import math
from pathlib import Path

import pandas as pd


def input_files(path, pattern):
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {path}")
    files = sorted(path.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern!r} in {path}")
    return files


def read_table(path):
    path = Path(path)
    if path.suffix.lower() == ".tsv":
        return pd.read_csv(path) # TODO: Check if necessary: , sep="\t")
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError(f"Unsupported table format: {path}")


def subject_frequencies(config):
    participants = read_table(config.participants_file)
    lookup = read_table(config.apf_age_file)
    for table, columns, path in (
        (participants, [config.participant_id_column, config.participant_age_column], config.participants_file),
        (lookup, [config.apf_age_column, config.apf_frequency_column], config.apf_age_file),
    ):
        missing = set(columns) - set(table.columns)  # TODO: not sure if this works when table has more columns than the two
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {path}")
    subject_ids = participants[config.participant_id_column]
    ages = pd.to_numeric(participants[config.participant_age_column], errors="raise")
    lookup_ages = pd.to_numeric(lookup[config.apf_age_column], errors="raise")
    lookup_frequencies = pd.to_numeric(lookup[config.apf_frequency_column], errors="raise")
    if subject_ids.isna().any() or subject_ids.duplicated().any():
        raise ValueError("Participant IDs must be present and unique")
    if lookup_ages.isna().any() or lookup_ages.duplicated().any():
        raise ValueError("Lookup ages must be present and unique")
    if any(not math.isfinite(age) or age < 0 or age != math.floor(age) for age in lookup_ages):
        raise ValueError("Lookup ages must be non-negative whole years")
    if any(not math.isfinite(freq) or freq <= 0 for freq in lookup_frequencies):
        raise ValueError("Lookup frequencies must be positive finite numbers")
    age_to_frequency = dict(zip(lookup_ages, lookup_frequencies))
    frequencies = {}
    for subject_id, age in zip(subject_ids, ages):
        if not math.isfinite(age) or age < 0:
            raise ValueError(f"Invalid age for participant {subject_id}: {age}")
        completed_age = math.floor(age)
        if completed_age in age_to_frequency:
            frequencies[str(subject_id)] = age_to_frequency[completed_age]
    return frequencies


def frequency_for_recording(frequencies, recording, config):
    subject_id = recording.removesuffix(config.recording_suffix)
    if subject_id not in frequencies:
        raise ValueError(f"No age-based APF found for recording {recording} (participant {subject_id})")
    return frequencies[subject_id]

