"""
Poisson from coin flips — a four-act mini animation.

    Act 1  SlotRule     one timeline, one coin per slot
    Act 2  ManyTrials   repeat the experiment, watch Bin(k, M*Delta) appear
    Act 3  DeltaToZero  shrink Delta, watch it become Poisson(M*l)
    Act 4  WaitingTime  "all tails so far" becomes exp(-Mx)

Render:  manim -pqh poisson_coins.py SlotRule ManyTrials DeltaToZero WaitingTime
"""

from manim import *
import numpy as np

config.background_color = "#0c0f14"

# ---------------------------------------------------------------- parameters
M = 1.0            # rate
L = 6.0            # length of the observation window
MEAN = M * L       # = 6, the Poisson mean every act keeps coming back to

INK = "#c9d4e3"    # body text
DIM = "#5d6b7d"    # structure, axes, dividers
EVENT = "#ffd166"  # a point of the process
COIN_H = "#ffd166"
COIN_T = "#2b3443"
BIN_C = "#4da3d4"  # the binomial histogram
POIS_C = "#ff7a8a"  # the Poisson limit

RNG = np.random.default_rng(20261019)

Tex.set_default(color=INK)
MathTex.set_default(color=INK)
Text.set_default(color=INK, font="sans-serif")


# ---------------------------------------------------------------- helpers
def poisson_pmf(ks, lam):
    ks = np.asarray(ks, dtype=float)
    out = np.exp(-lam + ks * np.log(lam) - np.array([np.sum(np.log(np.arange(1, k + 1))) for k in ks.astype(int)]))
    return out


def timeline(length=11.0):
    nl = NumberLine(
        x_range=[0, L, 1],
        length=length,
        include_numbers=True,
        include_tip=False,
        color=DIM,
        font_size=24,
    )
    nl.numbers.set_color(DIM)
    return nl


def slot_dividers(nl, delta, height=0.34, color=DIM, width=1.4):
    n = int(round(L / delta))
    g = VGroup()
    for j in range(n + 1):
        x = nl.n2p(j * delta)
        g.add(Line(x + DOWN * height / 2, x + UP * height / 2, color=color, stroke_width=width))
    return g


def coin(up, radius=0.17):
    face = Circle(radius=radius, stroke_width=2.0)
    if up:
        face.set_fill(COIN_H, opacity=1.0).set_stroke(COIN_H)
        label = Text("H", font_size=16, color="#0c0f14", weight=BOLD)
    else:
        face.set_fill(COIN_T, opacity=1.0).set_stroke(DIM)
        label = Text("T", font_size=16, color=DIM)
    return VGroup(face, label.move_to(face))


def histogram(axes, counts, total, kmax, color, opacity=0.85):
    """Rectangles for an empirical pmf, drawn against `axes`."""
    bars = VGroup()
    if total == 0:
        return bars
    unit = axes.c2p(1, 0)[0] - axes.c2p(0, 0)[0]
    for k in range(kmax + 1):
        h = counts[k] / total
        if h <= 1e-9:
            continue
        base = axes.c2p(k, 0)
        top = axes.c2p(k, h)
        bar = Rectangle(
            width=unit * 0.78,
            height=max(top[1] - base[1], 1e-3),
            fill_color=color,
            fill_opacity=opacity,
            stroke_width=0,
        )
        bar.move_to((base + top) / 2)
        bars.add(bar)
    return bars


def poisson_overlay(axes, lam, kmax):
    ks = np.arange(kmax + 1)
    ps = poisson_pmf(ks, lam)
    dots = VGroup(*[Dot(axes.c2p(k, p), radius=0.055, color=POIS_C) for k, p in zip(ks, ps)])
    stems = VGroup(
        *[
            Line(axes.c2p(k, 0), axes.c2p(k, p), color=POIS_C, stroke_width=2.0, stroke_opacity=0.5)
            for k, p in zip(ks, ps)
        ]
    )
    return VGroup(stems, dots)


def count_axes():
    ax = Axes(
        x_range=[-0.5, 16.5, 2],
        y_range=[0, 0.24, 0.05],
        x_length=11.0,
        y_length=3.9,
        tips=False,
        axis_config={"color": DIM, "stroke_width": 2, "font_size": 22},
        x_axis_config={"numbers_to_include": range(0, 17, 2)},
        y_axis_config={"numbers_to_include": [0.05, 0.10, 0.15, 0.20], "decimal_number_config": {"num_decimal_places": 2}},
    )
    for part in (ax.x_axis.numbers, ax.y_axis.numbers):
        part.set_color(DIM)
    return ax


# ================================================================ ACT 1
class SlotRule(Scene):
    """One run of the experiment: chop the window, flip a coin per slot."""

    def construct(self):
        title = Tex(r"A Poisson process is a very fast sequence of coin flips", font_size=40)
        self.play(Write(title), run_time=1.6)
        self.wait(0.6)
        self.play(title.animate.scale(0.62).to_edge(UP, buff=0.45), run_time=0.9)

        # --- the window -------------------------------------------------
        nl = timeline().shift(DOWN * 0.3)
        window = Tex(rf"length $\ell = {L:.0f}$,\qquad rate $M = {M:.0f}$", font_size=32)
        window.next_to(nl, DOWN, buff=0.9)
        self.play(Create(nl), run_time=1.2)
        self.play(FadeIn(window, shift=UP * 0.2))
        self.wait(0.5)

        # --- chop it ----------------------------------------------------
        delta = 0.5
        dividers = slot_dividers(nl, delta)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dividers], lag_ratio=0.04), run_time=1.6)

        brace = Brace(
            Line(nl.n2p(0), nl.n2p(delta)), direction=DOWN, color=DIM, buff=0.12
        )
        brace_lab = MathTex(r"\Delta = \tfrac{1}{2}", font_size=30).next_to(brace, DOWN, buff=0.1)
        self.play(GrowFromCenter(brace), FadeIn(brace_lab))
        self.wait(0.4)

        rule = MathTex(r"C_j \sim \text{Bernoulli}(M\Delta)", font_size=40)
        rule_val = MathTex(r"M\Delta = \tfrac{1}{2}", font_size=30, color=EVENT)
        rule.next_to(nl, UP, buff=2.05)
        rule_val.next_to(rule, DOWN, buff=0.25)
        self.play(FadeOut(window), Write(rule), run_time=1.2)
        self.play(FadeIn(rule_val, shift=UP * 0.15))
        self.wait(0.6)

        # --- flip, slot by slot ----------------------------------------
        n = int(round(L / delta))
        flips = RNG.random(n) < M * delta
        coins, points = VGroup(), VGroup()

        for j in range(n):
            center = nl.n2p((j + 0.5) * delta) + UP * 0.62
            c = coin(bool(flips[j])).move_to(center)
            spin = coin(not flips[j]).move_to(center)

            if j < 3:  # slow, so the rule is legible
                self.play(FadeIn(spin, scale=0.4), run_time=0.22)
                self.play(Transform(spin, c), run_time=0.18)
                self.play(Transform(spin, coin(not flips[j]).move_to(center)), run_time=0.14)
                self.play(Transform(spin, c), run_time=0.2)
                self.remove(spin)
                self.add(c)
            else:
                self.play(FadeIn(c, scale=0.5), run_time=0.14)
            coins.add(c)

            if flips[j]:
                d = Dot(nl.n2p((j + 0.5) * delta), radius=0.085, color=EVENT)
                points.add(d)
                self.play(
                    TransformFromCopy(c[0], d),
                    Flash(d, color=EVENT, line_length=0.14, num_lines=10, flash_radius=0.22),
                    run_time=0.3 if j < 3 else 0.16,
                )
        self.wait(0.5)

        # --- independence note ------------------------------------------
        indep = Tex(
            r"Every slot is its own isolated coin.\\ Slot 7 tells you nothing about slot 8.",
            font_size=30,
            color=DIM,
        ).next_to(nl, DOWN, buff=1.55)
        self.play(FadeOut(brace, brace_lab), FadeIn(indep, shift=UP * 0.2), run_time=1.0)
        self.wait(1.4)

        # --- the count --------------------------------------------------
        k = int(flips.sum())
        self.play(FadeOut(indep), run_time=0.5)
        tally = MathTex(rf"N = \sum_j C_j = {k}", font_size=40, color=EVENT)
        tally.next_to(nl, DOWN, buff=1.3)
        self.play(
            LaggedStart(*[Indicate(d, color=WHITE, scale_factor=1.6) for d in points], lag_ratio=0.12),
            run_time=1.1,
        )
        self.play(Write(tally), run_time=0.9)
        self.wait(1.2)

        self.play(
            FadeOut(coins, shift=UP * 0.4),
            FadeOut(rule, rule_val, tally, title),
            FadeOut(points, nl, dividers),
            run_time=1.1,
        )


# ================================================================ ACT 2
class ManyTrials(Scene):
    """Run that experiment thousands of times; the histogram is Bin(k, M*Delta)."""

    def construct(self):
        delta = 0.5
        n_slots = int(round(L / delta))
        kmax = 16

        head = Tex(r"Now run the whole window again. And again.", font_size=36).to_edge(UP, buff=0.5)
        self.play(Write(head), run_time=1.3)

        # strip at the top showing a single run
        nl = timeline(length=9.0).scale(0.85).next_to(head, DOWN, buff=0.6)
        dividers = slot_dividers(nl, delta, height=0.26)
        self.play(Create(nl), FadeIn(dividers), run_time=0.9)

        ax = count_axes().to_edge(DOWN, buff=1.05)
        xlab = MathTex(r"N = \text{points in the window}", font_size=28, color=DIM)
        xlab.next_to(ax.x_axis, DOWN, buff=0.35)
        self.play(Create(ax), FadeIn(xlab), run_time=1.1)

        trials = RNG.binomial(n_slots, M * delta, size=6000)
        counts = np.zeros(kmax + 1)
        bars = VGroup()

        trial_lab = VGroup(
            Text("runs", font_size=22, color=DIM),
            Integer(0, font_size=28, color=INK, edge_to_fix=LEFT),
        ).arrange(RIGHT, buff=0.25)
        trial_lab.to_corner(UL, buff=0.5)
        self.add(trial_lab)

        chunks = [1, 1, 1, 2, 5, 15, 25, 50, 100, 200, 400, 700, 1200, 1800, 1500]
        seen, shown = 0, VGroup()
        for i, size in enumerate(chunks):
            batch = trials[seen : seen + size]
            seen += size
            for k in batch:
                counts[min(k, kmax)] += 1

            # for the first few runs, actually show the points on the strip
            if i < 4:
                pts = VGroup()
                for k in batch:
                    where = RNG.choice(n_slots, size=min(k, n_slots), replace=False)
                    for j in where:
                        pts.add(Dot(nl.n2p((j + 0.5) * delta), radius=0.07, color=EVENT))
                self.play(FadeOut(shown, run_time=0.15), FadeIn(pts, run_time=0.25))
                shown = pts

            new_bars = histogram(ax, counts, seen, kmax, BIN_C)
            self.play(
                Transform(bars, new_bars) if len(bars) else FadeIn(new_bars),
                trial_lab[1].animate.set_value(seen),
                run_time=0.45 if i < 6 else 0.3,
            )
            if not len(bars):
                bars = new_bars

        self.play(FadeOut(shown), run_time=0.3)
        law = MathTex(r"N \sim \mathrm{Bin}\!\left(k,\, M\Delta\right),\qquad k = \ell/\Delta = 12", font_size=34)
        law.move_to(nl).set_color(BIN_C)
        self.play(FadeOut(nl, dividers), FadeIn(law, shift=UP * 0.2), run_time=1.0)
        self.wait(1.0)

        # the Poisson target, for comparison
        overlay = poisson_overlay(ax, MEAN, kmax)
        plab = MathTex(rf"\mathrm{{Poisson}}(M\ell) = \mathrm{{Poisson}}({MEAN:.0f})", font_size=30, color=POIS_C)
        plab.next_to(ax.c2p(12, 0.20), RIGHT, buff=0.1).shift(UP * 0.1)
        self.play(Create(overlay), FadeIn(plab), run_time=1.4)
        self.wait(0.8)

        gap = Tex(
            r"Same mean, too narrow: with $\Delta = \tfrac12$ there are only 12 coins,\\"
            r"and a slot can never hold two points.",
            font_size=30,
            color=DIM,
        ).next_to(ax, UP, buff=0.35)
        self.play(FadeOut(law), FadeIn(gap, shift=UP * 0.15), run_time=1.1)
        self.wait(2.0)
        self.play(FadeOut(gap, plab, overlay, bars, ax, xlab, head, trial_lab), run_time=1.0)


# ================================================================ ACT 3
class DeltaToZero(Scene):
    """Shrink Delta with k*M*Delta = M*l held fixed: the law of rare events."""

    def construct(self):
        kmax = 16
        head = Tex(r"Hold $k \cdot M\Delta = M\ell$ fixed, and let $\Delta \to 0$", font_size=38)
        head.to_edge(UP, buff=0.5)
        self.play(Write(head), run_time=1.4)

        ax = count_axes().to_edge(DOWN, buff=0.8)
        self.play(Create(ax), run_time=0.9)

        overlay = poisson_overlay(ax, MEAN, kmax)
        plab = MathTex(rf"\mathrm{{Poisson}}({MEAN:.0f})", font_size=30, color=POIS_C)
        plab.next_to(ax.c2p(13, 0.19), UR, buff=0.05)
        self.play(Create(overlay), FadeIn(plab), run_time=1.2)

        nl = timeline(length=9.0).scale(0.8).next_to(head, DOWN, buff=0.7)
        self.play(Create(nl), run_time=0.7)

        def make_readout(dstr, kstr, vstr):
            fields = VGroup(
                *[
                    VGroup(
                        MathTex(lhs, font_size=32),
                        MathTex(rhs, font_size=32, color=BIN_C),
                    ).arrange(RIGHT, buff=0.18)
                    for lhs, rhs in (
                        (r"\Delta =", dstr),
                        (r"k =", kstr),
                        (r"\mathrm{Var} =", vstr),
                    )
                ]
            ).arrange(RIGHT, buff=0.95)
            return fields

        readout = make_readout("0.5", "12", "3.00").next_to(nl, DOWN, buff=0.6)

        bars, dividers = VGroup(), VGroup()
        stages = [(0.5, r"0.5"), (0.25, r"0.25"), (0.1, r"0.1"), (0.02, r"0.02"), (0.004, r"0.004")]

        for i, (delta, dstr) in enumerate(stages):
            n_slots = int(round(L / delta))
            trials = RNG.binomial(n_slots, M * delta, size=40000)
            counts = np.bincount(np.minimum(trials, kmax), minlength=kmax + 1).astype(float)
            new_bars = histogram(ax, counts, trials.size, kmax, BIN_C)

            new_div = slot_dividers(
                nl, delta, height=0.22, width=1.2 if delta > 0.05 else 0.45, color=DIM
            )
            if delta <= 0.05:
                new_div.set_stroke(opacity=0.45)
            new_read = make_readout(
                dstr, f"{n_slots}", f"{n_slots * M * delta * (1 - M * delta):.2f}"
            ).move_to(readout)

            anims = [
                Transform(dividers, new_div) if len(dividers) else FadeIn(new_div),
                Transform(readout, new_read) if i else FadeIn(new_read),
                Transform(bars, new_bars) if len(bars) else FadeIn(new_bars),
            ]
            self.play(*anims, run_time=1.5 if i == 0 else 1.9)
            if not len(dividers):
                dividers = new_div
            if not len(bars):
                bars = new_bars
            if i == 0:
                readout = new_read
            self.wait(0.7)

        self.play(Indicate(plab, color=WHITE, scale_factor=1.2), run_time=1.0)
        limit = MathTex(
            r"\mathrm{Bin}\!\left(\ell/\Delta,\, M\Delta\right)\;\xrightarrow{\;\Delta \to 0\;}\;\mathrm{Poisson}(M\ell)",
            font_size=38,
        )
        limit.move_to(nl)
        self.play(FadeOut(nl, dividers), FadeIn(limit, shift=UP * 0.2), run_time=1.2)
        self.wait(2.0)
        self.play(FadeOut(limit, readout, bars, overlay, plab, ax, head), run_time=1.0)


# ================================================================ ACT 4
class WaitingTime(Scene):
    """All tails so far: (1 - M*Delta)^(x/Delta) -> exp(-Mx)."""

    def construct(self):
        head = Tex(r"And the wait for the first point?", font_size=38).to_edge(UP, buff=0.5)
        self.play(Write(head), run_time=1.2)

        delta = 0.5
        nl = timeline(length=9.5).scale(0.85).next_to(head, DOWN, buff=0.75)
        dividers = slot_dividers(nl, delta, height=0.26)
        self.play(Create(nl), FadeIn(dividers), run_time=1.0)

        # a run of tails, then the first head
        first = 5
        coins = VGroup()
        for j in range(first + 1):
            c = coin(j == first, radius=0.15).move_to(nl.n2p((j + 0.5) * delta) + UP * 0.5)
            coins.add(c)
            self.play(FadeIn(c, scale=0.5), run_time=0.22)
        hit = Dot(nl.n2p((first + 0.5) * delta), radius=0.085, color=EVENT)
        self.play(TransformFromCopy(coins[-1][0], hit), Flash(hit, color=EVENT, flash_radius=0.25), run_time=0.5)

        span = Brace(Line(nl.n2p(0), nl.n2p(first * delta)), direction=DOWN, color=DIM, buff=0.15)
        span_lab = MathTex(r"x", font_size=32).next_to(span, DOWN, buff=0.1)
        self.play(GrowFromCenter(span), FadeIn(span_lab), run_time=0.8)

        form = MathTex(
            r"\mathbb{P}(\text{wait} > x)", r"=", r"(1 - M\Delta)^{x/\Delta}", font_size=40
        )
        form[2].set_color(BIN_C)
        form.next_to(span_lab, DOWN, buff=0.55)
        self.play(Write(form), run_time=1.3)
        self.wait(1.2)

        # survival curves
        self.play(
            FadeOut(coins, hit, span, span_lab, nl, dividers),
            form.animate.scale(0.85).next_to(head, DOWN, buff=0.4),
            run_time=1.1,
        )

        ax = Axes(
            x_range=[0, 4, 1],
            y_range=[0, 1.05, 0.25],
            x_length=9.5,
            y_length=3.6,
            tips=False,
            axis_config={"color": DIM, "stroke_width": 2, "font_size": 22},
            x_axis_config={"numbers_to_include": [1, 2, 3, 4]},
            y_axis_config={"numbers_to_include": [0.5, 1.0], "decimal_number_config": {"num_decimal_places": 1}},
        ).to_edge(DOWN, buff=0.8)
        for part in (ax.x_axis.numbers, ax.y_axis.numbers):
            part.set_color(DIM)
        xl = MathTex(r"x", font_size=28, color=DIM).next_to(ax.x_axis, RIGHT, buff=0.2)
        self.play(Create(ax), FadeIn(xl), run_time=1.0)

        def staircase(d):
            pts = []
            n = int(4 / d)
            for j in range(n + 1):
                y = (1 - M * d) ** j
                pts.append(ax.c2p(j * d, y))
                pts.append(ax.c2p(min((j + 1) * d, 4), y))
            return VMobject(color=BIN_C, stroke_width=3.5).set_points_as_corners(pts)

        stair = staircase(0.5)
        self.play(Create(stair), run_time=1.5)
        self.wait(0.6)

        for d in (0.25, 0.1, 0.03):
            self.play(Transform(stair, staircase(d)), run_time=1.2)
            self.wait(0.35)

        curve = ax.plot(lambda x: np.exp(-M * x), x_range=[0, 4], color=POIS_C, stroke_width=4)
        clab = MathTex(r"e^{-Mx}", font_size=34, color=POIS_C).next_to(ax.c2p(1.5, np.exp(-1.5)), UR, buff=0.12)
        self.play(Create(curve), FadeIn(clab), run_time=1.3)
        self.wait(0.6)

        new_form = MathTex(
            r"\mathbb{P}(\text{wait} > x)", r"=", r"(1 - M\Delta)^{x/\Delta}",
            r"\;\xrightarrow{\;\Delta \to 0\;}\;", r"e^{-Mx}", font_size=34,
        )
        new_form[2].set_color(BIN_C)
        new_form[4].set_color(POIS_C)
        new_form.move_to(form)
        self.play(TransformMatchingTex(form, new_form), run_time=1.4)
        self.wait(1.2)

        punch = Tex(
            r"So drawing $E \sim \mathrm{Exp}(M)$ is the shortcut:\\"
            r"``flip the slot coins until the first head'', in one draw.",
            font_size=32,
        ).next_to(ax, UP, buff=0.3)
        self.play(FadeOut(new_form), FadeIn(punch, shift=UP * 0.2), run_time=1.2)
        self.wait(2.5)
        self.play(FadeOut(punch, curve, clab, stair, ax, xl, head), run_time=1.2)
