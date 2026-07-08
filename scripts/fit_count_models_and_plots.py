#!/usr/bin/env python3
"""
Fit count models for Zambia under-five mortality and generate diagnostic plots.

Requires output from prepare_zambia_u5m_data.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from statsmodels.discrete.count_model import (
    ZeroInflatedNegativeBinomialP,
    ZeroInflatedPoisson,
)

ROOT = Path(__file__).resolve().parents[1]


def prepare_model_data(df: pd.DataFrame) -> pd.DataFrame:
    model_df = df.copy()
    model_df = model_df.dropna(
        subset=[
            "u5_deaths",
            "survey_year",
            "residence",
            "wealth_quintile",
            "mother_education",
            "children_ever_born",
            "weight_pooled",
        ]
    )
    model_df["urban"] = (model_df["residence"] == "urban").astype(int)
    model_df["ceb_3plus"] = (model_df["children_ever_born"] >= 3).astype(int)
    return model_df


def fit_zip(model_df: pd.DataFrame):
    y = model_df["u5_deaths"]
    X = sm.add_constant(
        pd.DataFrame(
            {
                "urban": model_df["urban"],
                "ceb_3plus": model_df["ceb_3plus"],
                "mother_education": model_df["mother_education"],
                "wealth_quintile": model_df["wealth_quintile"],
                "survey_2007": (model_df["survey_year"] == 2007).astype(int),
                "survey_2014": (model_df["survey_year"] == 2014).astype(int),
                "survey_2018": (model_df["survey_year"] == 2018).astype(int),
                "survey_2024": (model_df["survey_year"] == 2024).astype(int),
            }
        )
    )
    infl = sm.add_constant(
        pd.DataFrame(
            {
                "urban": model_df["urban"],
                "wealth_quintile": model_df["wealth_quintile"],
                "survey_2007": (model_df["survey_year"] == 2007).astype(int),
                "survey_2014": (model_df["survey_year"] == 2014).astype(int),
                "survey_2018": (model_df["survey_year"] == 2018).astype(int),
                "survey_2024": (model_df["survey_year"] == 2024).astype(int),
            }
        )
    )
    model = ZeroInflatedPoisson(y, X, exog_infl=infl, inflation="logit")
    return model.fit(method="bfgs", maxiter=200, disp=False), X, infl


def fit_zinb(model_df: pd.DataFrame):
    y = model_df["u5_deaths"]
    X = sm.add_constant(
        pd.DataFrame(
            {
                "urban": model_df["urban"],
                "ceb_3plus": model_df["ceb_3plus"],
                "mother_education": model_df["mother_education"],
                "wealth_quintile": model_df["wealth_quintile"],
                "survey_2007": (model_df["survey_year"] == 2007).astype(int),
                "survey_2014": (model_df["survey_year"] == 2014).astype(int),
                "survey_2018": (model_df["survey_year"] == 2018).astype(int),
                "survey_2024": (model_df["survey_year"] == 2024).astype(int),
            }
        )
    )
    infl = sm.add_constant(
        pd.DataFrame(
            {
                "urban": model_df["urban"],
                "wealth_quintile": model_df["wealth_quintile"],
                "survey_2007": (model_df["survey_year"] == 2007).astype(int),
                "survey_2014": (model_df["survey_year"] == 2014).astype(int),
                "survey_2018": (model_df["survey_year"] == 2018).astype(int),
                "survey_2024": (model_df["survey_year"] == 2024).astype(int),
            }
        )
    )
    model = ZeroInflatedNegativeBinomialP(y, X, exog_infl=infl, inflation="logit", p=2)
    return model.fit(method="bfgs", maxiter=200, disp=False), X, infl


def plot_distribution(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(data=df, x="u5_deaths", hue="survey_label", ax=ax)
    ax.set_title("Distribution of under-five deaths per mother by survey wave")
    ax.set_xlabel("Number of under-five deaths")
    ax.set_ylabel("Number of mothers")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_trend(df: pd.DataFrame, out: Path) -> None:
    trend = (
        df.groupby("survey_year")
        .apply(
            lambda g: pd.Series(
                {
                    "mean_u5_deaths": np.average(g["u5_deaths"], weights=g["weight_pooled"]),
                }
            )
        )
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(trend["survey_year"], trend["mean_u5_deaths"], marker="o")
    ax.set_title("Weighted mean under-five deaths per mother by survey year")
    ax.set_xlabel("Survey year")
    ax.set_ylabel("Mean deaths per mother")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_observed_vs_predicted(y: pd.Series, pred_probs: np.ndarray, out: Path) -> None:
    counts = sorted(y.unique())
    obs = y.value_counts(normalize=True).reindex(counts, fill_value=0)
    pred = pd.Series(pred_probs[: len(counts)], index=counts)
    diff = obs - pred

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(counts, diff.values, marker="o")
    ax.axhline(0, linestyle="--", color="gray")
    ax.set_title("Observed minus predicted probability by death count")
    ax.set_xlabel("Number of under-five deaths")
    ax.set_ylabel("Observed - predicted")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "output" / "zambia_u5m_mother_pooled.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output" / "figures",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Pooled dataset not found at {args.input}. "
            "Upload DHS folders to data/ and run prepare_zambia_u5m_data.py first."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    model_df = prepare_model_data(df)

    plot_distribution(model_df, args.output_dir / "01_distribution_by_wave.png")
    plot_trend(model_df, args.output_dir / "02_mean_deaths_trend.png")

    zip_res, _, _ = fit_zip(model_df)
    zinb_res, _, _ = fit_zinb(model_df)

    pred_probs = zip_res.predict(which="prob").mean(axis=0)
    plot_observed_vs_predicted(
        model_df["u5_deaths"],
        pred_probs,
        args.output_dir / "03_observed_minus_predicted_zip.png",
    )

    with open(args.output_dir / "model_summary_zip.txt", "w", encoding="utf-8") as f:
        f.write(zip_res.summary().as_text())
    with open(args.output_dir / "model_summary_zinb.txt", "w", encoding="utf-8") as f:
        f.write(zinb_res.summary().as_text())

    print("Saved figures and model summaries to", args.output_dir)


if __name__ == "__main__":
    main()
