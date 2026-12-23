"""
Paper IX, assumption checks — which assumptions do the three simulations rest on?
================================================================================
Paper IX describes three models. This script takes them one at a time and turns their assumptions
on and off. Nothing is random unless stated.

    A  the bypass trap: the equations of Appendix B, solved for 20,000 combinations of parameters,
       with the sunset as the first version wrote it and with its sign corrected
    B  latency asymmetry: the published model, without the assumed advantage of being fast, and
       with other strengths than the published ones
    C  the bandwidth race: where the point of no return really lies in the published model

    python paper_ix_assumption_checks.py

Prints the tables and writes outputs/paper_ix_assumption_checks.png. Takes about a minute.
"""

import os

import numpy as np

COMBINATIONS = 20_000


# ── A. The bypass trap, Appendix B ──────────────────────────────────────────────

def draw_parameters(n=COMBINATIONS, seed=1):
    r = np.random.default_rng(seed)
    p = dict(alpha=r.uniform(0.005, 0.05, n),      # how fast dysfunction grows by itself
             push=r.uniform(0.005, 0.10, n),       # beta * K_R
             hides=r.uniform(0, 1, n),             # c_vis: how much the bypass hides
             cap=r.uniform(0, 1, n),               # c_cap: how much dysfunction limits the bypass
             invest=r.uniform(0.005, 0.08, n),     # gamma * R_B
             decay=r.uniform(0.001, 0.03, n))      # delta
    p["sunset"] = r.uniform(0, 1, n) * p["hides"]  # c_sunset, never more than c_vis
    return p


def appendix_b(kind, p, start=0.4, steps=6000, threshold=0.45, width=0.03):
    """kind: 'none', 'permanent', 'as written' (+c_sunset in B.9) or 'corrected' (-c_sunset)."""
    d, b = np.full(len(p["alpha"]), start), np.full(len(p["alpha"]), 0.1)
    sign = {"as written": 1, "corrected": -1}.get(kind, 0)
    for _ in range(steps):
        if kind == "none":
            b = np.zeros_like(d)
        on = 1 / (1 + np.exp(-(b - threshold) / width))
        hides = p["hides"] + sign * p["sunset"] * on
        seen = np.clip(d * (1 - hides * b), 0, None)
        most = np.maximum(1 - p["cap"] * d, 1e-6)
        d_next = np.clip(d + p["alpha"] * d * (1 - d) - p["push"] * seen, 0, 1)
        b = np.clip(b + p["invest"] * (1 - b / most) - p["decay"] * b, 0, most)
        d = d_next
    return d, b


def bypass():
    p = draw_parameters()
    end = {k: appendix_b(k, p)[0] for k in ("none", "permanent", "as written", "corrected")}
    healed = {k: d < 0.02 for k, d in end.items()}
    # At D = 0 the bypass settles at B0. The substrate heals exactly when what is still seen there
    # pushes harder than dysfunction grows.
    b0 = p["invest"] / (p["invest"] + p["decay"])
    rule = p["push"] * (1 - p["hides"] * b0) > p["alpha"]
    trap = healed["none"] & ~healed["permanent"]
    low, high = (appendix_b("permanent", p, start=s)[0] for s in (0.05, 0.95))
    print("A. THE BYPASS TRAP (Appendix B, 20,000 combinations)")
    for k, h in healed.items():
        print(f"  heals, {k:<12}{h.mean():.0%}")
    print(f"  the rule beta K_R (1 - c_vis B0) > alpha says the same in "
          f"{(rule == healed['permanent']).mean():.0%}")
    print(f"  heals without a bypass, trapped with a permanent one: "
          f"{trap.sum() / healed['none'].sum():.0%} of those that heal without")
    print(f"  of the trapped, the sunset frees: as written {healed['as written'][trap].mean():.0%}, "
          f"corrected {healed['corrected'][trap].mean():.0%}")
    worse = end["as written"] > end["permanent"] + 1e-3
    better = end["as written"] < end["permanent"] - 1e-3
    print(f"  the sunset as written: more dysfunction in {worse.mean():.0%}, "
          f"less in {better.mean():.0%}")
    print(f"  the starting point decides where a permanent bypass ends in "
          f"{(abs(low - high) > 0.02).mean():.1%}")
    nothing = dict(p, hides=np.zeros(COMBINATIONS))
    same = (appendix_b("permanent", nothing)[0] < 0.02) == healed["none"]
    print("  a permanent bypass that hides nothing heals in the same cases as no bypass: "
          f"{same.mean():.0%}")
    return p, end


# ── B. Reform against incumbent ─────────────────────────────────────────────────

def contest(d_r, d_i, k_r=0.08, k_i=0.10, boost=2.0, ratio=0.5, seeds=20, n=10, steps=300,
            tau_r=8, sigma=0.015):
    """The model of paper_ix_latency_asymmetry.py. Mean architecture quality at the end."""
    out = []
    for seed in range(seeds):
        r = np.random.default_rng(seed)
        reform = np.arange(n) < d_r
        incumbent = np.zeros(n, bool)
        incumbent[r.choice(n, size=d_i, replace=False)] = True
        tau_i = max(1, int(ratio * tau_r))
        fast = 1 + boost * (1 - tau_i / tau_r)
        a = np.zeros((steps, n))
        a[0] = 0.2
        for t in range(1, steps):
            seen_r = np.clip(a[max(0, t - tau_r)] + r.normal(0, sigma, n), 0, 1)
            seen_i = np.clip(a[max(0, t - tau_i)] + r.normal(0, sigma, n), 0, 1)
            step = (np.where(reform, k_r * (1 - seen_r), 0)
                    - np.where(incumbent, k_i * np.where(reform, fast, 1) * seen_i, 0)
                    - np.where(~reform & ~incumbent, 0.006 * a[t - 1], 0))
            a[t] = np.clip(a[t - 1] + step + r.normal(0, sigma * 0.3, n), 0, 1)
        out.append(a[-50:].mean())
    return float(np.mean(out))


def latency():
    print("\nB. REFORM AGAINST INCUMBENT (final quality, 0 to 1; 20 seeds)")
    by_reach = [contest(8, d) for d in range(1, 11)]
    print("  incumbent watches 1 to 10 of 10 dimensions, reform 8: "
          + " ".join(f"{v:.2f}" for v in by_reach))
    ratios = (0.13, 0.25, 0.5, 0.75, 1.0)
    for boost in (2.0, 0.0):
        name = "with the assumed boost" if boost else "without it"
        print(f"  tau_I/tau_R = {', '.join(map(str, ratios))}; {name}: "
              + " ".join(f"{contest(8, 7, boost=boost, ratio=x):.2f}" for x in ratios))
    strengths = (0.25, 0.5, 1, 2, 4, 8)
    table = {}
    for d_i, omega in ((10, 0.8), (5, 1.6)):
        table[omega] = [contest(8, d_i, k_i=0.08 / s, boost=0, ratio=1) for s in strengths]
        print(f"  Omega = {omega}; reform {', '.join(map(str, strengths))} times as strong: "
              + " ".join(f"{v:.2f}" for v in table[omega]))
    return by_reach, strengths, table


# ── C. The bandwidth race ───────────────────────────────────────────────────────

EFFECT, INERTIA, DEMAND, G_SAFE, G_CRIT, G_MAX = 0.08, 0.40, 0.012, 0.30, 1.80, 2.0
SYSTEMS = {"Federation": (1.00, 0.040, 0.06, 0.020), "Bypass-heavy": (0.50, 0.018, 0.22, 0.080),
           "Locked": (0.25, 0.010, 0.40, 0.180)}


def settled(gap, system, crowding=1.0):
    """Reform capacity once it has settled at a given gap, and how fast the gap then grows."""
    most, regrows, crisis, capture = system
    lost = crowding * (crisis * np.maximum(0, gap - G_SAFE) + capture * gap)
    r = regrows * most / (regrows + lost)
    return r, DEMAND - r * EFFECT / (1 + INERTIA * gap)


def race(system, gap=0.30, share=0.35, steps=3000, crowding=1.0):
    most, regrows, crisis, capture = system
    r, gaps, capacity = share * most, [], []
    for _ in range(steps):
        gaps.append(gap)
        capacity.append(r / most)
        change = DEMAND - r * EFFECT / (1 + INERTIA * gap)
        lost = crowding * (crisis * max(0, gap - G_SAFE) + capture * gap) * r
        r = min(max(r + regrows * (most - r) - lost, 0), most)
        gap = min(max(gap + change, 0), G_MAX)
    return np.array(gaps), np.array(capacity)


def bandwidth():
    print("\nC. THE BANDWIDTH RACE (all start at a gap of 0.30 with 35% of their capacity)")
    grid = np.linspace(0, 3, 30_001)
    points = {}
    for name, system in SYSTEMS.items():
        point = {w: grid[np.argmax(settled(grid, system, w)[1] > 0)] for w in (1.0, 0.0)}
        points[name] = point[1.0]
        gaps, capacity = race(system)
        spent = np.argmax(capacity <= 0.05) if (capacity <= 0.05).any() else None
        end = np.argmax(gaps >= G_CRIT) if (gaps >= G_CRIT).any() else None
        text = f"capacity below 5% at step {spent}, collapse at step {end}" if end else "recovers"
        none = f"{point[0.0]:.2f}" if point[0.0] else "none"
        print(f"  {name:<14}no return beyond a gap of {point[1.0]:.2f} "
              f"(if crises did not crowd out reform: {none}); {text}")
    for share in (0.35, 1.0):
        lost = [g for g in np.arange(0, 1.8, 0.05) if race(SYSTEMS["Locked"], g, share)[0][-1] > 1.5]
        print(f"  Locked, starting with {share:.0%} of its capacity: lost from a gap of {lost[0]:.2f}")
    print("  The equation in the text, G_trap = (1 - alpha / beta) / c, with alpha = 0.03:")
    for name, beta, c in (("Federation", 0.08, 0.3), ("Bypass-heavy", 0.05, 0.5), ("Locked", 0.02, 0.9)):
        g = (1 - 0.03 / beta) / c
        print(f"    {name:<14}" + (f"{g:.2f}" if g > 0 else "too slow already without any gap"))
    return points


def draw(a, b, c, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left"})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax, (p, end) = axes[0], a
    names = ["none", "permanent", "as written", "corrected"]
    share = [100 * (end[k] < 0.02).mean() for k in names]
    bars = ax.bar(range(4), share, color=["#6b7280", "#a16207", "#b91c1c", "#15803d"], width=0.65)
    ax.bar_label(bars, fmt="%.0f", padding=2)
    ax.set_xticks(range(4), ["No bypass", "Permanent\nbypass", "Sunset as\nfirst written",
                             "Sunset,\nsign corrected"])
    ax.set(ylabel="The real problem heals, % of combinations", ylim=(0, 100))
    ax.set_title("a  With the first sign, the sunset deepened the trap")
    ax, (by_reach, strengths, table) = axes[1], b
    ax.plot(strengths, table[0.8], "o-", color="#b91c1c", lw=2, label="Ω = 0.8")
    ax.plot(strengths, table[1.6], "s--", color="#1d4ed8", lw=2, label="Ω = 1.6")
    ax.set_xscale("log", base=2)
    ax.set_xticks(strengths, ["¼", "½", "1", "2", "4", "8"])
    ax.set(xlabel="How strong the reform is, against the incumbent",
           ylabel="Architecture quality at the end", ylim=(0, 1))
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("b  Ω = 1 is not a threshold: strength counts too")
    ax = axes[2]
    for (name, system), color, line in zip(SYSTEMS.items(), ("#15803d", "#a16207", "#b91c1c"),
                                           ("-", "--", "-")):
        ax.plot(race(system)[0][:200], color=color, ls=line, lw=2, label=name)
    ax.axhline(G_CRIT, color="#374151", ls=":", lw=1.2)
    ax.text(198, G_CRIT + 0.03, "operational collapse", ha="right", va="bottom", fontsize=8)
    ax.axhline(c["Locked"], color="#b91c1c", ls=":", lw=1.2)
    ax.text(198, c["Locked"] + 0.03, "Locked: no return beyond this", ha="right", va="bottom",
            fontsize=8, color="#b91c1c")
    ax.plot([34], [race(SYSTEMS["Locked"])[0][34]], "o", color="#b91c1c")
    ax.annotate("capacity spent:\nthe published point", (34, race(SYSTEMS["Locked"])[0][34]),
                xytext=(48, 0.62), fontsize=8, color="#b91c1c", va="center",
                arrowprops=dict(arrowstyle="-", color="#b91c1c", lw=0.8))
    ax.set(xlabel="Step", ylabel="Gap G", ylim=(0, 2.1), xlim=(0, 200))
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.27))
    ax.set_title("c  The locked regime was past no return at the start")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(w_pad=2.5)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved {path}")


if __name__ == "__main__":
    draw(bypass(), latency(), bandwidth(), "outputs/paper_ix_assumption_checks.png")
