"""Type II variance analysis for IQA metric only analysis"""

import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import f
from statsmodels.stats.anova import anova_lm

from utils.pedcp_workflow import WorkflowPaths
from utils.project_config import load_project_config

from .cp import IDS
from .joint import metric_values

PARAMETERS = {
    "gaussian_blur": "sigma_px",
    "elastic_grid": "displacement_fraction",
    "gauss_noise": "std_fraction",
    "random_gamma": "gamma",
    "dilate": "iterations",
    "erode": "iterations",
}
FORMULA = "mean ~ (cell_line + seeding_density + channel + parameter_value) ** 2"


def fit_metric(groups: pd.DataFrame) -> pd.DataFrame:
    """Recover nucleus-level OLS statistics without building a multi-million-row design."""
    data = groups.loc[groups["count"] > 0].copy()
    data["seeding_density"] = data.seeding_density.astype(str)
    weights = data["count"]
    model = smf.wls(FORMULA, data, weights=weights).fit()
    table = anova_lm(model, typ=2)

    # Identical predictors within groups: add back variation around each group mean.
    within = ((weights - 1) * data["var"].fillna(0)).sum()
    center = np.average(data["mean"], weights=weights)
    total = within + (weights * (data["mean"] - center) ** 2).sum()
    residual = within + model.ssr
    df = weights.sum() - model.model.rank
    table.loc["Residual", ["sum_sq", "df"]] = residual, df
    terms = table.index != "Residual"
    table.loc[terms, "F"] = table.sum_sq[terms] / table.df[terms] / (residual / df)
    table["PR(>F)"] = f.sf(table.F, table.df, df)
    table["eta2"] = table.sum_sq / total
    table["partial_eta2"] = (table.sum_sq / (table.sum_sq + residual)).where(terms)
    return table.reset_index(names="term").assign(n_obs=weights.sum(), formula=FORMULA)


def metric_anova() -> pd.DataFrame:
    """Fit each metric by degradation family using the full IQA sampling plan."""
    paths = WorkflowPaths(load_project_config())
    root = paths.reference.parent / "iqa_metrics" / "production"
    spec = json.loads((root / "run.json").read_text())
    plan = pd.read_parquet(root / "sampling_plan.parquet").set_index(IDS)
    if not plan.index.is_unique:
        raise ValueError("Duplicate nuclei in the IQA sampling plan")
    catalog = pd.read_csv(paths.degradations / "degradation_catalog.csv")
    descriptors = catalog.set_index(["transform", "level"]).descriptor_json
    parts = []
    for i, label in enumerate(spec["labels"][1:], 1):
        family, level = label.split("/")
        params = json.loads(descriptors.at[(family, level)])["parameters"]
        values = metric_values(root, spec, i, plan.index).astype(float)
        for channel in spec["channels"]:
            grouped = values[channel][spec["metrics"]].groupby(
                [plan.cell_line, plan.seeding_density]
            )
            stats = grouped.agg(["count", "mean", "var"]).stack(level="metric_name")
            parts.append(
                stats.reset_index().assign(
                    transform_name=family,
                    parameter_value=params[PARAMETERS[family]],
                    channel=channel,
                )
            )
    keys = ["transform_name", "metric_name"]
    fits = pd.concat(parts).groupby(keys).apply(fit_metric)
    return fits.reset_index(level=keys).reset_index(drop=True)
