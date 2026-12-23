"""
Paper XIII, stability check — when does the legitimacy trap exist?
==================================================================
Paper XIII describes the governed system as x(t+1) = 0.95 x(t) + ..., which returns to its target
by itself. The published figures were made with 1.05 (see "Corrections vs. original version" in
paper_xiii_legitimacy_trap.py), a system that drifts away from its target unless it is actively
governed. This script keeps the model of that file and varies the factor `a`:

    a < 1   problems heal by themselves        a = 1   they stay        a > 1   they grow

With full reaction gain K and legitimacy L the governed system is stable when a - L K < 1, that is
for L above

    L* = (a - 1) / K

For a <= 1 there is no such threshold. A trap can still appear in two cases: when problems neither
heal nor grow (a = 1), and when openness is close to zero, so that nothing rebuilds trust.

    python paper_xiii_stability_check.py

Prints the tables and writes outputs/paper_xiii_stability_check.png
"""

import os

import numpy as np

STEPS, BURN, RUNS = 320, 20, 400
DROP, RECOVERY, BETA, DELTA = 0.12, 0.03, 0.08, 0.005
PROCESS, NOISE, HAZARD = 0.01, 0.05, 0.02


def gain(a):
    """LQR gain per dimension for Q = 1, R = 0.1."""
    p = 1.0
    for _ in range(5000):
        p = 1 + a * a * p - (a * p) ** 2 / (0.1 + p)
    return a * p / (0.1 + p)


def simulate(a, trust, openness=1.0, shock=0.0, at=50, drop=DROP, recovery=RECOVERY, shown=1.0,
             betrayal=0.5, seed=1, runs=RUNS):
    """Returns legitimacy over time (steps x runs) and the step at which hiding was revealed.
    `shown`: how much of the true state is reported (lambda in the paper)."""
    rng = np.random.default_rng(seed)
    k = gain(a)
    x, guess = np.zeros((runs, 2)), np.zeros((runs, 2))
    doubt, trust = np.ones((runs, 1)), np.full((runs, 1), float(trust))
    shown, openness = np.full((runs, 1), float(shown)), np.full((runs, 1), float(openness))
    hidden, before, revealed = np.zeros((runs, 1)), None, np.full(runs, -1)
    past = np.zeros((STEPS, runs))
    for t in range(STEPS):
        act = -k * guess
        x = a * x + trust * act + rng.normal(0, PROCESS ** 0.5, x.shape)
        if t == at:
            x[:, 0] += shock
        noise = NOISE / np.maximum(trust, 1e-6)
        y = x + rng.normal(0, 1, x.shape) * noise ** 0.5
        ahead, spread = a * guess + trust * act, a * a * doubt + PROCESS
        weight = spread / (spread + noise)
        guess, doubt = ahead + weight * (y - ahead), (1 - weight) * spread
        gap = ((shown * x) ** 2).sum(axis=1, keepdims=True)
        rate = np.where(gap > (gap if before is None else before), drop, recovery)
        out = np.zeros((runs, 1), bool)
        was_open = openness.copy()
        hiding = (shown < 1) & (revealed[:, None] < 0)
        if hiding.any():
            hidden += np.where(hiding, (((1 - shown) * x) ** 2).sum(axis=1, keepdims=True), 0)
            out = hiding & (rng.random((runs, 1)) < 1 - np.exp(-HAZARD * hidden))
            revealed[out[:, 0]] = t
            shown, openness = np.where(out, 1.0, shown), np.where(out, 1.0, openness)
        trust = np.clip(trust - rate * gap + BETA * was_open - betrayal * out + DELTA, 0, 1)
        past[t], before = trust[:, 0], gap
    return past, revealed


def trapped(past):
    """The paper's criterion: below 0.25 at some point, and on average below 0.5 at the end."""
    return (past[BURN:].min(axis=0) < 0.25) & (past[-50:].mean(axis=0) < 0.5)


GROWTH = [0.95, 0.98, 1.0, 1.02, 1.05]
OPENNESS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]
BORROWED = {"drop": 0.25, "recovery": 0.02, "betrayal": 3.0}


def report():
    print("Share of runs that end in the trap\n"
          f"{'a':<7}{'K':<8}{'L*':<8}{'large shock (3),':<20}{'shock 2, trust 0.1,':<22}"
          f"{'shock 2, trust 0.1,'}\n{'':<23}{'trust 0.7, open':<20}{'open':<22}little openness")
    rows = []
    for a in GROWTH:
        k, share = gain(a), [trapped(simulate(a, *case)[0]).mean() for case in (
            (0.7, 1.0, 3.0, 50), (0.1, 1.0, 2.0, 0), (0.1, 0.3, 2.0, 0))]
        rows.append(share)
        limit = f"{(a - 1) / k:.3f}" if a > 1 else "none"
        print(f"{a:<7}{k:<8.2f}{limit:<8}{share[0]:<20.0%}{share[1]:<22.0%}{share[2]:.0%}")

    print("\nAsymmetry (drop : recovery), large shock. Share trapped")
    ratios, mean = [1, 2, 4, 10], (DROP * RECOVERY) ** 0.5
    print(f"{'a':<7}" + "".join(f"{f'{r}:1':<9}" for r in ratios))
    for a in GROWTH:
        print(f"{a:<7}" + "".join(
            f"{trapped(simulate(a, 0.7, 1.0, 3.0, drop=d, recovery=mean ** 2 / d)[0]).mean():<9.0%}"
            for d in (mean * r ** 0.5 for r in ratios)))

    print("\nOpenness, large shock, trust 0.7. Share trapped")
    print(f"{'':<18}" + "".join(f"{o:<7}" for o in OPENNESS))
    opened = {}
    for a in (0.95, 1.05):
        for name, kind in (("built", {}), ("borrowed", BORROWED)):
            opened[a, name] = [trapped(simulate(a, 0.7, o, 3.0, **kind)[0]).mean()
                               for o in OPENNESS]
            print(f"a = {a} {name:<9}" + "".join(f"{v:<7.0%}" for v in opened[a, name]))

    print("\nStarting at trust 0.3 without any shock and without any intervention")
    for a in (0.95, 1.05):
        for openness in (1.0, 0.2):
            past, _ = simulate(a, 0.3, openness)
            steps = np.median((past >= 0.6).argmax(axis=0) + 1)
            print(f"  a = {a}, openness {openness}: back at 0.6 after {steps:.0f} steps (median), "
                  f"trapped {trapped(past).mean():.0%}")

    print("\nBorrowed legitimacy (trust 0.55, openness 0.2, 30 % of the state shown)")
    for a in (0.95, 1.05):
        past, when = simulate(a, 0.55, 0.2, shown=0.3, **BORROWED)
        honest, _ = simulate(a, 0.55, 0.2, **BORROWED)
        known = when >= 0
        after = [np.argmax(past[t:, i] >= 0.6) for i, t in enumerate(when)
                 if t >= 0 and (past[t:, i] >= 0.6).any()]
        print(f"  a = {a}: revealed in {known.mean():.0%}; lowest trust "
              f"{np.median(past.min(0)):.2f} (honest twin {np.median(honest.min(0)):.2f}); back at "
              f"0.6 after {np.median(after):.0f} steps (median); trapped {trapped(past).mean():.0%} "
              f"(honest twin {trapped(honest).mean():.0%})")
    return np.array(rows), opened


def draw(rows, opened, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left"})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    names = ["Large shock, trust 0.7, open", "Smaller shock, trust 0.1, open",
             "Smaller shock, 0.1, less open"]
    for i, (name, color, mark) in enumerate(zip(names, ("#b91c1c", "#1d4ed8", "#a16207"), "osD")):
        axes[0].plot(GROWTH, 100 * rows[:, i], color=color, marker=mark, lw=2, label=name)
    axes[0].axvline(1, color="#6b7280", ls=":", lw=1)
    axes[0].text(0.997, 104, "problems heal", ha="right", fontsize=8, color="#4b5563")
    axes[0].text(1.003, 104, "problems grow", fontsize=8, color="#4b5563")
    axes[0].set(xlabel="a: what is left of a problem after one step, if nobody acts",
                ylabel="Runs that end in the trap, %", ylim=(-3, 112))
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 0.88))
    axes[0].set_title("a  With openness, only what does not heal traps")
    for a, color in ((0.95, "#15803d"), (1.05, "#b91c1c")):
        past, _ = simulate(a, 0.7, 1.0, 3.0)
        axes[1].plot(np.median(past, axis=1), color=color, lw=2,
                     label=f"a = {a}: "
                     + ("heals (paper text)" if a < 1 else "grows (paper figures)"))
    axes[1].set(xlim=(30, 120), ylim=(-0.03, 1.12), xlabel="Step (shock at 50)",
                ylabel="Legitimacy L, median")
    axes[1].legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 0.2))
    axes[1].set_title("b  The same shock in the two systems")
    for (a, name), color, line, mark in (((0.95, "built"), "#15803d", "-", "o"),
                                         ((0.95, "borrowed"), "#15803d", "--", "s"),
                                         ((1.05, "built"), "#b91c1c", "-", "o")):
        axes[2].plot(OPENNESS, [100 * v for v in opened[a, name]], color=color, ls=line,
                     marker=mark, lw=2, label=f"a = {a}, {name} legitimacy")
    axes[2].set(xlabel="Openness (transparency T)", ylabel="Runs that end in the trap, %",
                ylim=(-3, 112))
    axes[2].legend(frameon=False, fontsize=8, loc="center right")
    axes[2].set_title("c  Where problems heal, openness closes the trap")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2.5)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    draw(*report(), "outputs/paper_xiii_stability_check.png")
