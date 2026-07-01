from __future__ import annotations

from inspect import signature

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.miscmodels.ordinal_model import OrderedModel

import config
from utils import cliffs_delta, write_csv


def _one_hot_encoder() -> OneHotEncoder:
    params = {
        "drop": "first",
        "handle_unknown": "ignore",
    }
    if "sparse_output" in signature(OneHotEncoder).parameters:
        params["sparse_output"] = False
    else:
        params["sparse"] = False
    return OneHotEncoder(**params)


def _make_preprocessor() -> tuple[ColumnTransformer, list[str], list[str]]:
    categorical = [config.EXERCISE_COL, config.LEISURE_COL]
    numeric = [column for column in config.MODEL_PREDICTORS if column not in categorical]
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler(with_mean=False)),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", _one_hot_encoder()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, numeric),
            ("cat", cat_pipe, categorical),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return preprocessor, numeric, categorical


def _feature_names(preprocessor: ColumnTransformer, numeric: list[str], categorical: list[str]) -> list[str]:
    names = list(numeric)
    encoder = preprocessor.named_transformers_["cat"].named_steps["one_hot"]
    names.extend(encoder.get_feature_names_out(categorical).tolist())
    return names


def _fit_ordered_model(y: pd.Series, x: pd.DataFrame):
    model = OrderedModel(y.astype(int), x, distr="logit")
    return model.fit(method="bfgs", maxiter=1000, disp=False)


def _or_table(result, feature_names: list[str]) -> pd.DataFrame:
    conf = result.conf_int()
    table = pd.DataFrame(
        {
            "term": result.params.index,
            "coef": result.params.values,
            "odds_ratio": np.exp(result.params.values),
            "ci_low": np.exp(conf[0].values),
            "ci_high": np.exp(conf[1].values),
            "p_value": result.pvalues.values,
        }
    )
    return table[table["term"].isin(feature_names)].reset_index(drop=True)


def _model_frame(df: pd.DataFrame) -> pd.DataFrame:
    return df[[config.TARGET, config.GENDER_COL, *config.MODEL_PREDICTORS]].dropna().copy()


def run_ordinal_models(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    model_df = _model_frame(df)
    y = model_df[config.TARGET].astype(int)
    x = model_df[config.MODEL_PREDICTORS]

    preprocessor, numeric, categorical = _make_preprocessor()
    x_prep = preprocessor.fit_transform(x)
    feature_names = _feature_names(preprocessor, numeric, categorical)
    x_model = pd.DataFrame(x_prep, columns=feature_names, index=x.index)

    results = {
        "overall": _or_table(_fit_ordered_model(y, x_model), feature_names),
    }

    for gender_code, label in [(1, "boys"), (2, "girls")]:
        gender_df = model_df.loc[model_df[config.GENDER_COL] == gender_code]
        y_gender = gender_df[config.TARGET].astype(int)
        x_gender = gender_df[config.MODEL_PREDICTORS]
        x_gender_prep = preprocessor.transform(x_gender)
        x_gender_model = pd.DataFrame(x_gender_prep, columns=feature_names, index=x_gender.index)
        results[label] = _or_table(_fit_ordered_model(y_gender, x_gender_model), feature_names)

    return results


def run_gender_item_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in config.PSYCH_ITEMS:
        boys = pd.to_numeric(df.loc[df[config.GENDER_COL] == 1, column], errors="coerce").dropna()
        girls = pd.to_numeric(df.loc[df[config.GENDER_COL] == 2, column], errors="coerce").dropna()
        if len(boys) == 0 or len(girls) == 0:
            rows.append(
                {
                    "item": column,
                    "boys_n": len(boys),
                    "girls_n": len(girls),
                    "boys_mean": np.nan,
                    "girls_mean": np.nan,
                    "boys_median": np.nan,
                    "girls_median": np.nan,
                    "u_statistic": np.nan,
                    "p_value": np.nan,
                    "cliffs_delta_boys_minus_girls": np.nan,
                }
            )
            continue

        u_stat, p_value = mannwhitneyu(boys, girls, alternative="two-sided")
        rows.append(
            {
                "item": column,
                "boys_n": len(boys),
                "girls_n": len(girls),
                "boys_mean": boys.mean(),
                "girls_mean": girls.mean(),
                "boys_median": boys.median(),
                "girls_median": girls.median(),
                "u_statistic": u_stat,
                "p_value": p_value,
                "cliffs_delta_boys_minus_girls": cliffs_delta(boys, girls),
            }
        )
    return pd.DataFrame(rows)


def save_analysis_outputs(model_tables: dict[str, pd.DataFrame], gender_tests: pd.DataFrame) -> None:
    for label, table in model_tables.items():
        write_csv(table, config.TABLES_DIR / f"ordinal_logit_{label}.csv")
    write_csv(gender_tests, config.TABLES_DIR / "gender_item_tests.csv")
