#!/usr/bin/env python3
"""
Prepare pooled Zambia DHS mother-level under-five mortality count data.

Expects IR + BR folders under data/ (see data/README.md for layout).
Builds u5_deaths per woman from birth recode, merges woman-level covariates
from IR, harmonizes across waves, and rescales survey weights for pooling.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyreadstat

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"

WAVES = [
    {"survey_year": 2001, "label": "2001/02", "br_dir": "ZMBR42DT_2001", "ir_dir": "ZMIR42DT_2001"},
    {"survey_year": 2007, "label": "2007", "br_dir": "ZMBR51DT_2007", "ir_dir": "ZMIR51DT_2007"},
    {"survey_year": 2014, "label": "2013/14", "br_dir": "ZMBR61DT_2014", "ir_dir": "ZMIR61DT_2014"},
    {"survey_year": 2018, "label": "2018", "br_dir": "ZMBR71DT_2018", "ir_dir": "ZMIR71DT_2018"},
    {"survey_year": 2024, "label": "2024", "br_dir": "ZMBR81DT_2024", "ir_dir": "ZMIR81DT_2024"},
]

IR_KEEP = [
    "caseid",
    "v001",
    "v002",
    "v003",
    "v005",
    "v021",
    "v022",
    "v024",
    "v025",
    "v130",
    "v131",
    "v157",
    "v158",
    "v190",
    "v201",
    "v213",
    "v226",
    "v438",
    "v714",
    "v715",
    "v717",
    "v730",
    "v701",
    "v702",
    "v703",
    "v704",
    "v714a",
    "v715a",
    "v717a",
    "v730a",
    "v701a",
    "v702a",
    "v703a",
    "v704a",
    "v106",
    "v107",
    "v113",
    "v115",
    "v116",
    "v130a",
    "v131a",
    "v157a",
    "v158a",
    "v190a",
    "v201a",
    "v213a",
    "v226a",
    "v438a",
    "v714b",
    "v715b",
    "v717b",
    "v730b",
    "v701b",
    "v702b",
    "v703b",
    "v704b",
    "v106a",
    "v107a",
    "v113a",
    "v115a",
    "v116a",
    "m15_1",
    "m17_1",
    "m18_1",
    "m19_1",
    "midx1",
    "bord",
    "b0",
    "b11",
    "b13",
    "b17",
    "b19",
    "b20",
    "b21",
    "b22",
    "b23",
    "b24",
    "bord_01",
    "b0_01",
    "b11_01",
    "b13_01",
    "b17_01",
    "b19_01",
    "b20_01",
    "b21_01",
    "b22_01",
    "b23_01",
    "b24_01",
]


def find_dta_file(folder: Path) -> Path:
    candidates = sorted(folder.glob("*.DTA")) + sorted(folder.glob("*.dta"))
    if not candidates:
        raise FileNotFoundError(f"No .dta file found in {folder}")
    if len(candidates) > 1:
        # Prefer standard FL recode names when multiple files exist.
        preferred = [p for p in candidates if p.stem.upper().endswith("FL")]
        if preferred:
            return preferred[0]
    return candidates[0]


def read_dta(path: Path) -> pd.DataFrame:
    df, _ = pyreadstat.read_dta(path, apply_value_formats=False)
    df.columns = [c.lower() for c in df.columns]
    return df


def is_under5_death(row: pd.Series) -> bool:
    """Classify a birth record as under-five death using DHS BR variables."""
    alive = row.get("b7")
    if pd.isna(alive) or alive != 0:
        return False

    age_years = row.get("b5")
    age_months = row.get("b6")

    if pd.notna(age_years) and 0 <= age_years <= 4:
        return True

    # DHS code 996 = died before first birthday; use months.
    if pd.notna(age_years) and age_years == 996 and pd.notna(age_months) and 0 <= age_months < 60:
        return True

    if pd.isna(age_years) and pd.notna(age_months) and 0 <= age_months < 60:
        return True

    return False


def build_u5_deaths_from_br(br: pd.DataFrame) -> pd.DataFrame:
    required = {"caseid", "b7"}
    missing = required - set(br.columns)
    if missing:
        raise ValueError(f"Birth recode missing required columns: {sorted(missing)}")

    br = br.copy()
    br["u5_death_birth"] = br.apply(is_under5_death, axis=1).astype(int)
    counts = (
        br.groupby("caseid", as_index=False)["u5_death_birth"]
        .sum()
        .rename(columns={"u5_death_birth": "u5_deaths"})
    )
    return counts


def pick_existing_columns(df: pd.DataFrame, candidates: Iterable[str]) -> list[str]:
    return [c for c in candidates if c in df.columns]


def harmonize_ir(ir: pd.DataFrame) -> pd.DataFrame:
    out = ir.copy()

    if "v025" in out.columns:
        out["residence"] = out["v025"].map({1: "urban", 2: "rural"})
    elif "v024" in out.columns:
        out["residence"] = out["v024"].map({1: "urban", 2: "rural"})

    if "v190" in out.columns:
        out["wealth_quintile"] = out["v190"].where(out["v190"].between(1, 5))
    elif "v190a" in out.columns:
        out["wealth_quintile"] = out["v190a"].where(out["v190a"].between(1, 5))

    if "v106" in out.columns:
        out["mother_education"] = out["v106"].where(out["v106"].between(0, 3))
    elif "v106a" in out.columns:
        out["mother_education"] = out["v106a"].where(out["v106a"].between(0, 3))

    if "v701" in out.columns:
        out["mother_religion"] = out["v701"]
    elif "v130" in out.columns:
        out["mother_religion"] = out["v130"]

    if "v201" in out.columns:
        out["children_ever_born"] = out["v201"].where(out["v201"] >= 0)
    elif "v201a" in out.columns:
        out["children_ever_born"] = out["v201a"].where(out["v201a"] >= 0)

    if "v012" in out.columns:
        out["mother_age"] = out["v012"].where(out["v012"].between(15, 49))

    if "v717" in out.columns:
        out["water_source"] = out["v717"]
    elif "v717a" in out.columns:
        out["water_source"] = out["v717a"]

    if "v730" in out.columns:
        out["toilet_facility"] = out["v730"]
    elif "v730a" in out.columns:
        out["toilet_facility"] = out["v730a"]

    if "v714" in out.columns:
        out["cooking_fuel"] = out["v714"]
    elif "v714a" in out.columns:
        out["cooking_fuel"] = out["v714a"]

    if "v438" in out.columns:
        out["mother_smokes"] = out["v438"].map({0: 0, 1: 1})
    elif "v438a" in out.columns:
        out["mother_smokes"] = out["v438a"].map({0: 0, 1: 1})

    # Most recent birth characteristics when present on IR.
    for src, dst in [
        ("bord_01", "birth_order"),
        ("b11_01", "preceding_birth_interval"),
        ("b0_01", "multiple_birth"),
        ("b13_01", "birth_weight_reported"),
        ("b20_01", "place_of_delivery"),
        ("b21_01", "delivery_assistance"),
        ("b19_01", "anc_visits"),
    ]:
        if src in out.columns:
            out[dst] = out[src]

    return out


def rescale_pooled_weights(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "v005" not in out.columns:
        raise ValueError("v005 survey weight not found in IR data")

    out["weight_raw"] = out["v005"] / 1_000_000.0
    n_surveys = out["survey_year"].nunique()
    survey_ns = out.groupby("survey_year")["caseid"].transform("count")
    total_n = len(out)
    out["weight_pooled"] = out["weight_raw"] * (survey_ns / total_n) * n_surveys
    out["cluster_id"] = (
        out["survey_year"].astype(str) + "_" + out["v021"].astype(str)
    )
    return out


def process_wave(wave: dict, data_root: Path) -> pd.DataFrame:
    br_folder = data_root / wave["br_dir"]
    ir_folder = data_root / wave["ir_dir"]

    if not br_folder.exists():
        raise FileNotFoundError(f"Missing BR folder: {br_folder}")
    if not ir_folder.exists():
        raise FileNotFoundError(f"Missing IR folder: {ir_folder}")

    br_path = find_dta_file(br_folder)
    ir_path = find_dta_file(ir_folder)

    print(f"Processing {wave['label']}")
    print(f"  BR: {br_path}")
    print(f"  IR: {ir_path}")

    br = read_dta(br_path)
    ir = read_dta(ir_path)

    counts = build_u5_deaths_from_br(br)
    keep_cols = pick_existing_columns(ir, IR_KEEP)
    if "caseid" not in keep_cols:
        raise ValueError(f"IR file for {wave['label']} does not contain caseid")

    ir_sub = harmonize_ir(ir[keep_cols].copy())
    merged = ir_sub.merge(counts, on="caseid", how="left")
    merged["u5_deaths"] = merged["u5_deaths"].fillna(0).astype(int)
    merged["survey_year"] = wave["survey_year"]
    merged["survey_label"] = wave["label"]
    return merged


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, sub in df.groupby("survey_year"):
        w = sub["weight_raw"] if "weight_raw" in sub.columns else pd.Series(1, index=sub.index)
        mean_deaths = np.average(sub["u5_deaths"], weights=w)
        zero_share = np.average((sub["u5_deaths"] == 0).astype(int), weights=w)
        rows.append(
            {
                "survey_year": year,
                "survey_label": sub["survey_label"].iloc[0],
                "n_women": len(sub),
                "weighted_mean_u5_deaths": round(mean_deaths, 4),
                "weighted_share_zero": round(zero_share, 4),
                "max_deaths": int(sub["u5_deaths"].max()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DATA_ROOT,
        help="Root folder containing ZMIR* and ZMBR* directories",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output",
        help="Directory for processed outputs",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    for wave in WAVES:
        frames.append(process_wave(wave, args.data_root))

    pooled = pd.concat(frames, ignore_index=True)
    pooled = rescale_pooled_weights(pooled)
    summary = build_summary(pooled)

    pooled_path = args.output_dir / "zambia_u5m_mother_pooled.csv"
    summary_path = args.output_dir / "zambia_u5m_wave_summary.csv"
    pooled.to_csv(pooled_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\nPooled dataset saved to:", pooled_path)
    print("Wave summary saved to:", summary_path)
    print("\nWave summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
