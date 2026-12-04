from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Traffic-light rules: (metric, direction, green boundary, red boundary, source); "higher" means higher is better
# Gini and PSI bands are common industry practice (verify); the binomial bands follow the BCBS traffic-light idea (verify)
LIGHT_RULES = {
    "gini": ("higher", 0.50, 0.35, "industry practice for retail PD discrimination (verify)"),
    "psi": ("lower", 0.10, 0.25, "industry practice for population stability (verify)"),
    "binomial_p": ("higher", 0.05, 0.01, "BCBS Working Paper 14 traffic-light approach (verify)"),
    "relative_error": ("lower", 0.10, 0.25, "project rule for back-test predicted / realised - 1 (absolute)"),
    "rmse_share": ("lower", 0.25, 0.50, "project rule for out-of-time RMSE / development mean"),
    "test_pass_rate": ("higher", 1.0, 1.0, "project rule: every implementation check of the latest run passes"),
}
TIER_RULE = ("Tier 1: an estimate or calculator used directly for regulatory capital or IFRS 9 provisions; "
             "Tier 2: any other estimate, calculator or benchmark (stress, economic capital, pricing, challengers); "
             "Tier 3: descriptive or reporting only")
SEVERITIES = ("high", "medium", "low")


def light(metric: str, value: float | None) -> str:
    # Green, amber or red for a metric value under LIGHT_RULES; grey when the value is missing
    # Boundaries are inclusive on the green side and exclusive on the red side
    if value is None or pd.isna(value):
        return "grey"
    direction, green, red, _ = LIGHT_RULES[metric]
    v = float(value)
    if direction == "higher":
        return "green" if v >= green else ("amber" if v >= red else "red")
    return "green" if v <= green else ("amber" if v < red else "red")


def tier(kind: str, uses: str) -> int:
    # Risk tier from the model kind and its uses, following TIER_RULE
    # uses is a comma-separated list such as "capital, provisions"
    used = {u.strip() for u in uses.split(",") if u.strip()}
    if kind in ("estimate", "calculator") and used & {"capital", "provisions"}:
        return 1
    return 2 if kind != "descriptive" else 3


def finding_id(step: str, model_id: str, n: int) -> str:
    # Stable finding identifier: F-<step>-<model id>-<three-digit number>
    # Numbered within a step and model so reruns give the same ids
    return f"F-{step}-{model_id}-{n:03d}"


def markdown_table(df: pd.DataFrame) -> str:
    # A pipe table from a data frame, pipes inside cells escaped, missing values shown blank
    # Header, separator and one line per row
    def cell(v) -> str:
        return "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v).replace("|", "\\|").replace("\n", " ")

    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "| " + " | ".join("---" for _ in df.columns) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def test_lights_known() -> tuple[bool, str]:
    # Boundary cases: Gini 0.50 green, 0.35 amber, 0.349 red; PSI 0.10 green, 0.249 amber, 0.25 red; missing grey
    cases = [("gini", 0.50, "green"), ("gini", 0.35, "amber"), ("gini", 0.349, "red"), ("psi", 0.10, "green"),
             ("psi", 0.249, "amber"), ("psi", 0.25, "red"), ("binomial_p", 0.2, "green"), ("binomial_p", 0.005, "red"),
             ("relative_error", 0.30, "red"), ("gini", None, "grey")]
    bad = [(m, v, light(m, v), w) for m, v, w in cases if light(m, v) != w]
    return not bad, f"{len(cases)} boundary cases, wrong={bad or 'none'}"


def test_tier_and_ids_known() -> tuple[bool, str]:
    # Tier: estimate for capital -> 1, benchmark for capital -> 2, descriptive -> 3; id format and Markdown escaping
    ok_tier = tier("estimate", "capital, stress") == 1 and tier("benchmark", "capital") == 2 and tier("descriptive", "provisions") == 3
    ok_id = finding_id("7.2", "M2-PIT", 3) == "F-7.2-M2-PIT-003"
    md = markdown_table(pd.DataFrame({"a": ["x|y"], "b": [None]}))
    ok_md = md == "| a | b |\n| --- | --- |\n| x\\|y |  |\n"
    return ok_tier and ok_id and ok_md, f"tier rule ok={ok_tier}, finding id ok={ok_id}, Markdown escaping ok={ok_md}"


def run_self_tests() -> list[tuple[str, bool, str]]:
    # Run every Module 7 known-answer self-test
    # Return (name, passed, detail) tuples ready for Checks.add
    return [("self_test_traffic_lights", *test_lights_known()), ("self_test_tier_id_markdown", *test_tier_and_ids_known())]
