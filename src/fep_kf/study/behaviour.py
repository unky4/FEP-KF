"""Model-free tests that patients and controls learned from outcomes, pooled over both task versions.

The analysis plan was stated on 16 Oct 2026, before the tests were run.

Data are the model's own input files (same 65 participants and valid trials as the model fit).

Definitions
    * Valid trials only; a stay/shift pair needs two consecutive valid trials in the same block.
    * Four-armed: 4 blocks x 75 trials; win = chosen reward above the participant's median valid reward.
    * Two-armed: 5 blocks x 20 trials; win = reward of 1.

Pre-stated tests (within group, one-sided)
    * Primary: pooled win-stay above chance (25% four-armed, 50% two-armed).
    * Secondary: pooled best-option choice above chance (two-armed 40/40 block excluded).
    * Model: ``(measure - chance) ~ 1 + version`` (four-armed -0.5, two-armed +0.5); intercept > 0.

Robustness (per version): win-stay, best option, matching-law slope, reward advantage over random
choice (four-armed only).

Writes ``$FEP_RESULTS/behaviour/{subject_measures,pooled_tests,per_version_tests}.csv``.

Usage::

    fep-kf behaviour
"""

from __future__ import annotations

import argparse
import logging
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

from ..stats import ols, one_sided_t
from ..utils import configure_logging, ensure_dir
from .data import read_bandit_frames
from .paths import StudyPaths

log = logging.getLogger(__name__)

VERSION_CODE = {"four-armed": -0.5, "two-armed": 0.5}
CHANCE = {"four-armed": 0.25, "two-armed": 0.50}

BANDIT_BLOCK = 75
BANDIT_BLOCKS = 4
BANDIT_MIN_VALID = 10
BINARY_BLOCK = 20
BINARY_BLOCKS = 5
#: Two-armed programmed schedule: wins per 20-trial block for options A and B.
BINARY_PAYOFF = np.array([[16, 0], [8, 8], [16, 2], [0, 10], [16, 0]], dtype=float)
BINARY_ALLOCATION = BINARY_PAYOFF[:, 0] / BINARY_PAYOFF.sum(axis=1)
#: Block -> best option; block 1 (40/40) has no best option.
BINARY_BEST = {0: 1, 2: 1, 3: 2, 4: 1}


def win_stay(choices: np.ndarray, valid: np.ndarray, trial: np.ndarray, block_len: int, win: np.ndarray) -> float:
    """P(stay | win) over consecutive valid within-block trial pairs.

    NaN unless there is at least one win pair and one loss pair.
    """
    ws = wsh = ls = lsh = 0
    for i in range(len(choices) - 1):
        if not (valid[i] and valid[i + 1]) or trial[i + 1] != trial[i] + 1:
            continue
        if (trial[i] - 1) // block_len != (trial[i + 1] - 1) // block_len:
            continue
        stay = choices[i + 1] == choices[i]
        if win[i]:
            ws, wsh = ws + stay, wsh + (not stay)
        else:
            ls, lsh = ls + stay, lsh + (not stay)
    if ws + wsh == 0 or ls + lsh == 0:
        return np.nan
    return ws / (ws + wsh)


def matching_slope(allocation: np.ndarray, choice_prop: np.ndarray, block: np.ndarray) -> float:
    """OLS slope of choice proportion on programmed allocation.

    Needs valid choices in at least 3 blocks; otherwise NaN.
    """
    ok = ~np.isnan(choice_prop)
    if len(set(block[ok])) < 3:
        return np.nan
    return stats.linregress(allocation[ok], choice_prop[ok]).slope


def four_armed_measures(frames: dict[str, pd.DataFrame]) -> list[dict]:
    rows = []
    for grp, d in frames.items():
        for sid, s in d.groupby("ID"):
            s = s.sort_values("trial_ID")
            c, v, t = s.choices.values, s.is_valid.values.astype(bool), s.trial_ID.values
            r = s.chosen_reinforcements.values.astype(float)
            opts = s[[f"reinforcements_{k}" for k in range(1, 5)]].values
            blocks = [slice(b * BANDIT_BLOCK, (b + 1) * BANDIT_BLOCK) for b in range(BANDIT_BLOCKS)]
            # Programmed allocation from the participant's own payoffs (one control had a different sequence)
            allocation = np.concatenate([opts[b].sum(0) / opts[b].sum() for b in blocks])
            choice_prop = np.concatenate(
                [
                    [np.mean(c[(t > b * BANDIT_BLOCK) & (t <= (b + 1) * BANDIT_BLOCK) & v] == k) for k in range(1, 5)]
                    for b in range(BANDIT_BLOCKS)
                ]
            )
            ws = win_stay(c, v, t, BANDIT_BLOCK, r > np.median(r[v])) if v.sum() >= BANDIT_MIN_VALID else np.nan
            rows.append(
                dict(
                    id=sid,
                    group=grp,
                    version="four-armed",
                    n_valid=v.sum(),
                    win_stay=ws,
                    best_option=np.mean(c[v] == opts[v].argmax(1) + 1),
                    reward_advantage=np.mean(r[v] - opts[v].mean(1)),
                    matching_slope=matching_slope(allocation, choice_prop, np.repeat(np.arange(BANDIT_BLOCKS), 4)),
                )
            )
    return rows


def two_armed_measures(d: pd.DataFrame) -> list[dict]:
    rows = []
    for sid, s in d.groupby("ID"):
        s = s.sort_values("trial_ID")
        c, v, t = s.choices.values, s.is_valid.values.astype(bool), s.trial_ID.values
        r = s.chosen_reinforcements.values.astype(float)
        blk = (t - 1) // BINARY_BLOCK
        m = v & np.isin(blk, list(BINARY_BEST))
        best = np.mean(c[m] == np.vectorize(BINARY_BEST.get)(blk[m])) if m.any() else np.nan
        choice_prop = np.array(
            [np.mean(c[v & (blk == b)] == 1) if (v & (blk == b)).any() else np.nan for b in range(BINARY_BLOCKS)]
        )
        rows.append(
            dict(
                id=sid,
                group=s.group.iloc[0],
                version="two-armed",
                n_valid=v.sum(),
                win_stay=win_stay(c, v, t, BINARY_BLOCK, r == 1),
                best_option=best,
                reward_advantage=np.nan,
                matching_slope=matching_slope(BINARY_ALLOCATION, choice_prop, np.arange(BINARY_BLOCKS)),
            )
        )
    return rows


def pooled_intercept_test(y: np.ndarray, version: np.ndarray) -> dict[str, float]:
    """``y ~ 1 + version``; one-sided test of the intercept (average over versions) > 0."""
    ok = ~np.isnan(y)
    y = y[ok]
    fit = ols(y, np.column_stack([np.ones(ok.sum()), version[ok]]))
    b0, se0 = fit.beta[0], fit.se[0]
    t = fit.t(0)
    q = stats.t.ppf(0.975, fit.dof)
    return dict(
        n=len(y),
        intercept=b0,
        ci_low=b0 - q * se0,
        ci_high=b0 + q * se0,
        t=t,
        df=fit.dof,
        p_one_sided=stats.t.sf(t, fit.dof),
        version_coef=fit.beta[1],
        version_p_two_sided=fit.p_two_sided(1),
    )


def run_tests(subj: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pooled = []
    for grp, g in subj.groupby("group"):
        for measure, role in [("win_stay", "primary"), ("best_option", "secondary")]:
            y = (g[measure] - g.chance).values
            tt = one_sided_t(y)
            pooled.append(
                dict(
                    group=grp,
                    measure=measure,
                    role=role,
                    **pooled_intercept_test(y, g.vcode.values),
                    ttest_mean=tt["mean"],
                    ttest_t=tt["t"],
                    ttest_df=tt["df"],
                    ttest_p_one_sided=tt["p_one_sided"],
                )
            )

    per_version = []
    for (ver, grp), g in subj.groupby(["version", "group"]):
        for measure, mu in [
            ("win_stay", CHANCE[ver]),
            ("best_option", CHANCE[ver]),
            ("matching_slope", 0.0),
            ("reward_advantage", 0.0),
        ]:
            if g[measure].notna().any():
                per_version.append(
                    dict(version=ver, group=grp, measure=measure, chance=mu, **one_sided_t(g[measure].values, mu))
                )
    return pd.DataFrame(pooled), pd.DataFrame(per_version)


def main(argv: Sequence[str] | None = None) -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    configure_logging()
    paths = StudyPaths.from_env()
    out = ensure_dir(paths.behaviour)

    subj = pd.DataFrame(
        four_armed_measures(read_bandit_frames(paths)) + two_armed_measures(pd.read_csv(paths.binary_model_input))
    )
    subj["chance"] = subj.version.map(CHANCE)
    subj["vcode"] = subj.version.map(VERSION_CODE)
    subj.to_csv(out / "subject_measures.csv", index=False)

    pooled, per_version = run_tests(subj)
    pooled.to_csv(out / "pooled_tests.csv", index=False)
    per_version.to_csv(out / "per_version_tests.csv", index=False)

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.precision", 4):
        log.info("Participants:\n%s", subj.groupby(["version", "group"]).size())
        log.info("POOLED (pre-stated)\n%s", pooled)
        log.info("PER VERSION (robustness)\n%s", per_version)
    log.info(
        "Excluded from win-stay (no win or no loss pairs / <%d valid): %s",
        BANDIT_MIN_VALID,
        subj.loc[subj.win_stay.isna(), ["id", "version", "n_valid"]].to_dict("records"),
    )


if __name__ == "__main__":
    main()
