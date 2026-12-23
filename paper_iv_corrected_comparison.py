"""
Paper IV, corrected comparison — what the published simulation shows, and what it does not
==========================================================================================
The published simulator (paper_iv_commons_requisite_variety.py) reported that state management
does worse than open access, and explained it by late, one-dimensional observation. A re-reading
of the code in December 2026 found that the information channels it describes are not connected:

  * `t_obs = t - lag` is computed in observe_resource() but never used: no regime sees late.
  * Each regime has its own extraction rule. The state may take 30 % of the observed stock every
    month, the community 6.4 %, while the resource grows by at most 8 % a month.
  * The slow signal (K_obs) and the spatial distribution never enter a decision.
  * One random seed was used.

This script keeps the published resource model unchanged and asks two questions:

  1. What explains the published ranking? (the published rules, with shares swapped)
  2. What do speed, spatial detail and the slow signal contribute when every regime follows the
     SAME harvest rule and only the information differs?

    python paper_iv_corrected_comparison.py

Prints both tables and writes outputs/paper_iv_corrected_comparison.png
"""

import os

import numpy as np

N_PATCHES, N_USERS, T = 12, 20, 360
K_BASE, R_GROWTH, COLLAPSE = 100.0, 0.08, 0.20
FAST_SIGMA, MED_AMP, SLOW_AMP, SLOW_PERIOD = 3.0, 8.0, 20.0, 240
RUNS = 500

_gap = np.abs(np.subtract.outer(np.arange(N_PATCHES), np.arange(N_PATCHES)))
COUPLING = np.where((_gap > 0) & (_gap <= 2), 0.02, 0.0)


def slow_capacity(t):
    """A slow cycle: 80 at month 60, 120 at month 180, 80 again at month 300."""
    return K_BASE - SLOW_AMP * np.sin(2 * np.pi * t / SLOW_PERIOD)


def capacity(t):
    return slow_capacity(t) + MED_AMP * np.sin(2 * np.pi * t / 12)


def run(harvest, seed=0, runs=RUNS):
    """`harvest(rng, history, t)` returns extraction per run and patch. Returns three numbers per
    run: mean stock (share of capacity), share of months in collapse, mean harvest per month."""
    rng = np.random.default_rng(seed)
    stock = np.full((runs, N_PATCHES), 0.7 * K_BASE)
    history, left, taken = [], np.zeros((T, runs)), np.zeros((T, runs))
    for t in range(T):
        history.append(stock)
        room = capacity(t)
        take = np.minimum(harvest(rng, history, t), stock)
        stock = (stock + R_GROWTH * stock * (1 - stock / room) + stock @ COUPLING
                 - stock * COUPLING.sum(axis=1) + rng.normal(0, FAST_SIGMA, stock.shape) - take)
        stock = np.clip(stock, 0, 1.5 * room)
        left[t] = stock.sum(axis=1) / (N_PATCHES * room)
        taken[t] = take.sum(axis=1)
    return left.mean(axis=0), (left < COLLAPSE).mean(axis=0), taken.mean(axis=0)


# ── 1. The published rules ───────────────────────────────────────────────────────────────────
def published(regime, share=None, lag=0):
    """The published extraction rules, with the share and the lag as switches."""
    share = {"state": 0.30, "community": R_GROWTH * 0.8, "bioregional": R_GROWTH}.get(
        regime) if share is None else share

    def harvest(rng, history, t):
        now = history[-1]
        noise = 8.0 if regime in ("open access", "state") else 1.0
        seen = np.maximum(history[max(0, t - lag)].sum(axis=1)
                          + rng.normal(0, noise, len(now)), 0.1)[:, None]
        shape = (len(now), N_USERS)
        if regime == "open access":
            users = np.clip(2.0 * rng.uniform(0.8, 1.5, shape), 0, seen / N_USERS * 1.8)
        elif regime == "state":
            users = seen * share / N_USERS * (0.7 * rng.uniform(0.5, 1.0, shape) + 0.3 * 1.4)
        else:
            season = 0.7 + 0.3 * np.sin(2 * np.pi * t / 12) if regime == "bioregional" else 1.0
            fair = seen * share * season / N_USERS
            spread, limit = (0.06, 1.2) if regime == "bioregional" else (0.15, 1.5)
            extra = rng.normal(0, spread, shape)
            users = fair * (1 + extra)
            if regime == "community":
                users = np.where(extra > 0.1, users * 0.6, users)
            users = np.clip(users, 0, fair * limit)
        return users.sum(axis=1, keepdims=True) * now / np.maximum(
            now.sum(axis=1, keepdims=True), 0.01)
    return harvest


# ── 2. One rule for everyone; only the information differs ───────────────────────────────────
def same_rule(share=None, lag=1, every=1, local=False, slow=False):
    """With `share`: always that share of the stock that is seen. Without: a rule that takes what
    the resource can renew at its most productive, and less in proportion when the stock is seen
    to be below half of capacity. `lag`: age of the information in months. `every`: months
    between decisions. `local`: each patch is seen by itself. `slow`: the slow change in
    capacity is known; otherwise it is believed to be constant."""
    memory = {}

    def harvest(rng, history, t):
        now = history[-1]
        if t % every == 0 or "amount" not in memory:
            seen = history[max(0, t - lag)]
            seen = seen if local else np.repeat(seen.mean(axis=1, keepdims=True), N_PATCHES, 1)
            if share is None:
                room = slow_capacity(max(0, t - lag)) if slow else K_BASE
                rate = R_GROWTH / 2 * np.minimum(1, seen / (room / 2))
            else:
                rate = share
            memory["amount"] = rate * seen
        amount = memory["amount"]
        if local:
            return amount
        return amount.sum(axis=1, keepdims=True) * now / np.maximum(
            now.sum(axis=1, keepdims=True), 0.01)
    return harvest


RANKING = [
    ("Open access, as published", published("open access")),
    ("State, as published (30% a month)", published("state")),
    ("Community, as published (6.4%)", published("community")),
    ("Bioregional, as published (8% x season)", published("bioregional")),
    ("State with the community's share (6.4%)", published("state", R_GROWTH * 0.8)),
    ("... and information 12 months old", published("state", R_GROWTH * 0.8, lag=12)),
    ("Community with the state's share (30%)", published("community", 0.30)),
]
INFORMATION = [
    ("Fixed share 6.4%, 1 month old", same_rule(0.064)),
    ("Fixed share 6.4%, 12 months old", same_rule(0.064, 12, 12)),
    ("Fixed share 4%, 1 month old", same_rule(0.04)),
    ("Fixed share 4%, 12 months old", same_rule(0.04, 12, 12)),
    ("Fixed share 4%, 60 months old", same_rule(0.04, 60, 12)),
    ("Cautious rule, 1 month old, average only", same_rule()),
    ("Cautious rule, 12 months old, average only", same_rule(None, 12, 12)),
    ("Cautious rule, 60 months old, average only", same_rule(None, 60, 12)),
    ("Cautious rule, 1 month old, every patch seen", same_rule(local=True)),
    ("Cautious rule, 1 month old, slow signal known", same_rule(slow=True)),
    ("Cautious rule, 1 month old, both", same_rule(local=True, slow=True)),
]


def table(title, cases):
    print(f"\n{title}\n{'':<50}{'mean stock':>11}{'months in collapse (5-95 %)':>31}{'harvest':>9}")
    rows = []
    for name, harvest in cases:
        left, collapse, taken = run(harvest)
        low, high = np.percentile(collapse, [5, 95])
        rows.append((name, left.mean(), collapse.mean(), taken.mean()))
        print(f"{name:<50}{left.mean():>10.1%}"
              f"{f'{collapse.mean():.1%} ({low:.0%} to {high:.0%})':>31}{taken.mean():>9.1f}")
    return rows


def draw(first, second, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left"})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, rows, title in (
            (axes[0], first, "a  The published rules: the share decides the ranking"),
            (axes[1], second, "b  One rule for everyone, only the information differs")):
        names, collapse = [r[0] for r in rows], [100 * r[2] for r in rows]
        colors = ["#b45309" if v > 60 else "#d97706" if v > 15 else "#15803d" for v in collapse]
        ax.barh(range(len(rows)), collapse, color=colors, height=0.66)
        for y, v in enumerate(collapse):
            ax.text(v + 1.2, y, f"{v:.0f}", va="center", fontsize=8)
        ax.set(yticks=range(len(rows)), yticklabels=names, xlim=(0, 110),
               xlabel="Months in collapse, % (average of 500 runs)")
        ax.invert_yaxis()
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    print(f"Averages over {RUNS} runs with different random shocks. Harvest: units a month, all "
          "patches.")
    first = table("1. THE PUBLISHED RULES", RANKING)
    second = table("2. ONE RULE FOR EVERYONE, ONLY THE INFORMATION DIFFERS", INFORMATION)
    draw(first, second, "outputs/paper_iv_corrected_comparison.png")
