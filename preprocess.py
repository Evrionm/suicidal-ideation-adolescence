from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

import config
from utils import require_files, write_csv


MISSING_CODE_FRAGMENTS = [
    "문1)",
    "문2)",
    "문4)",
    "문7)",
    "문9/15)",
    "문10/16)",
    "문11/17)",
    "문12/18)",
    "문13/19)",
    "문17/23)",
    "문18/25)",
    "문20/27)",
    "문21/30)",
    "문24)",
    "문28)",
    "문28/38)",
    "문29)",
    "문30/40)",
    "문31/41)",
    "문32/42)",
    "문34/44)",
    "문35/45)",
    "문37/47)",
    "문53)",
    "배문3)",
    "배문6)",
    "배문7)",
]

COMPOSITE_KEYWORDS = {
    "문4)": "부모님_존중",
    "문5/7)": "선생님_존중",
    "문7)": "선생님_존중",
    "문9/15)": "부모님_체벌욕설",
    "문10/16)": "친구_폭력",
    "문11/17)": "온라인_폭력",
    "문12/18)": "가정_방임",
    "문28/38)": "학교생활_만족도",
    "문35/45)": "인권_의견",
    "문37/47)": "차별_경험",
    "문53)": "권리_보장",
}

SOCIAL_SUPPORT_FRAGMENT = "문23-2/32-2)"


def _load_variable_selection() -> pd.DataFrame:
    if config.VARIABLE_SELECTION_XLSX.exists():
        return pd.read_excel(config.VARIABLE_SELECTION_XLSX)
    if config.VARIABLE_SELECTION_XLSX_LEGACY.exists():
        return pd.read_excel(config.VARIABLE_SELECTION_XLSX_LEGACY)
    if config.VARIABLE_SELECTION_CSV.exists():
        return pd.read_csv(config.VARIABLE_SELECTION_CSV, encoding="utf-8")
    require_files([config.VARIABLE_SELECTION_XLSX], config.MDIS_URL)
    raise AssertionError("unreachable")


def _select_variables(raw: pd.DataFrame, variable_selection: pd.DataFrame) -> pd.DataFrame:
    use_col = "사용"
    name_col = "변수명"
    if use_col not in variable_selection.columns or name_col not in variable_selection.columns:
        raise ValueError(f"The variable-selection file must include '{use_col}' and '{name_col}' columns.")

    selected = variable_selection.loc[variable_selection[use_col] == 1, name_col].tolist()
    available = [column for column in selected if column in raw.columns]
    missing = sorted(set(selected) - set(available))
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"Selected variables are missing from the raw data: {preview}")
    return raw[available].copy()


def _replace_missing_codes(df: pd.DataFrame) -> pd.DataFrame:
    for column in df.columns:
        if any(fragment in column for fragment in MISSING_CODE_FRAGMENTS):
            df[column] = df[column].replace([9, 99], np.nan)
    return df


def _winsorize_social_support(df: pd.DataFrame) -> pd.DataFrame:
    matching = [column for column in df.columns if SOCIAL_SUPPORT_FRAGMENT in column]
    if not matching:
        return df

    column = matching[0]
    df[column] = df[column].replace(99999, np.nan)
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df[column] = df[column].clip(lower=lower, upper=upper)
    df[column] = df[column].fillna(0)
    return df


def _add_composites(df: pd.DataFrame) -> pd.DataFrame:
    grouped: dict[str, list[str]] = defaultdict(list)
    for column in df.columns:
        for keyword, new_name in COMPOSITE_KEYWORDS.items():
            if keyword in column:
                grouped[new_name].append(column)

    for new_name, columns in grouped.items():
        df[new_name] = df[columns].mean(axis=1)

    columns_to_drop = sorted({column for columns in grouped.values() for column in columns})
    return df.drop(columns=columns_to_drop)


def _validate_analysis_columns(df: pd.DataFrame) -> None:
    required = [
        config.GENDER_COL,
        config.TARGET,
        *config.MODEL_PREDICTORS,
        *config.PSYCH_ITEMS,
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(f"Required analysis columns are missing after preprocessing: {preview}")


def _make_english_dataset(df: pd.DataFrame) -> pd.DataFrame:
    selected = [column for column in config.ENGLISH_COLUMN_MAP if column in df.columns]
    english = df[selected].rename(columns=config.ENGLISH_COLUMN_MAP).copy()
    english["gender"] = english["gender"].map(config.GENDER_LABELS)
    english["suicidal_ideation_past_12m"] = english["suicidal_ideation_past_12m"].map(
        config.SUICIDAL_IDEATION_LABELS
    )
    english["leisure_satisfaction_past_12m"] = english["leisure_satisfaction_past_12m"].map(config.FREE_TIME_LABELS)

    for item in [
        "self_lonely_without_reason",
        "self_anxious_without_reason",
        "self_sad_or_depressed_without_reason",
        "self_feels_worthy_person",
        "self_has_many_strengths",
        "self_little_to_be_proud_of_r",
    ]:
        if item in english.columns:
            english[item] = english[item].map(config.LIKERT_LABELS)

    for item in [
        "perceived_rights_respect_home",
        "perceived_rights_respect_school",
        "perceived_rights_respect_online",
    ]:
        if item in english.columns:
            english[item] = english[item].map(config.RIGHTS_RESPECT_LABELS)

    return english


def load_and_preprocess() -> tuple[pd.DataFrame, pd.DataFrame]:
    require_files([config.RAW_DATA_FILE], config.MDIS_URL)
    raw = pd.read_csv(config.RAW_DATA_FILE, encoding="cp949")
    variable_selection = _load_variable_selection()

    if config.SCHOOL_LEVEL_COL not in raw.columns:
        raise ValueError(f"The raw data must include '{config.SCHOOL_LEVEL_COL}'.")

    raw = raw[raw[config.SCHOOL_LEVEL_COL] != 1].reset_index(drop=True)
    df = _select_variables(raw, variable_selection)
    df = _replace_missing_codes(df)
    df = _winsorize_social_support(df)
    df = _add_composites(df)
    df = df.dropna().reset_index(drop=True)
    _validate_analysis_columns(df)
    english = _make_english_dataset(df)
    return df, english


def save_processed(korean_df: pd.DataFrame, english_df: pd.DataFrame) -> None:
    write_csv(korean_df, config.PROCESSED_DIR / "processed_data.csv")
    write_csv(english_df, config.PROCESSED_DIR / "processed_data_english.csv")
