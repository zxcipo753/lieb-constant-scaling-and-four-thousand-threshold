#!/usr/bin/env python3
"""Exact finite certificates for the marked Pieri and character estimates."""

import ast
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import comb, factorial, isqrt, prod
from pathlib import Path


def need(ok, message):
    if not ok:
        raise ArithmeticError(message)


def fall(x, k):
    return prod(range(x - k + 1, x + 1)) if x >= k else 0


def parts(n, top=None):
    if not n:
        yield ()
        return
    for j in range(min(n, top if top is not None else n), 0, -1):
        for tail in parts(n - j, j):
            yield (j,) + tail


def degree(p):
    a = [x + len(p) - j - 1 for j, x in enumerate(p)]
    return (
        factorial(sum(p))
        * prod(x - y for j, x in enumerate(a) for y in a[j + 1 :])
        // prod(factorial(x) for x in a)
    )


def strip(q, b, r, witness=None):
    """Check the highest even sector on boxes of column excess vectors."""
    i = 2 * (b // 2)

    def raw(v):
        return F(
            comb(r + v - 1, v) * comb(q + b - 2, v),
            comb(q, v) * comb(2 * q + r + b - 2, v),
        )

    if raw(i) <= 1:
        return 0
    need(i in (q, q - 1), "top-sector range")
    theta = 1 - max(raw(2), raw(i - 2))
    need(theta > 0, "proper even reserve")
    Q = [F(comb(q, l), comb(r + l - 1, l)) for l in range(i + 1)]
    scalar = []
    for d in range(i):
        l = i - d
        M = comb(q, l)
        scalar.append(F(1) if not d else F(comb(i, l), comb(b - l, d)) / M)

    # Integer Newton differences share one denominator. Form exact ratios
    # only after the integer recurrence.
    @lru_cache(maxsize=96)
    def gain(upper):
        p = [1] + [0] * i
        for j in range(1, i + 1):
            u = 2 * q - i + j - 1 - upper[j - 1]
            for d in range(j, 0, -1):
                p[d] = (u + d) * p[d] + d * p[d - 1]
            p[0] *= u
        inv = F(1)
        total = F(0)
        for d in range(1, i):
            inv *= F(i - d + 1, i - d + 1 + upper[d - 1])
            loss = F(comb(q - i + d, d) * p[d], p[0])
            total += Q[i - d] * max(0, scalar[d] * inv - loss)
        return total

    def top_bounds(lower):
        js = range(b - i, b)
        nrs = [q + j - 1 - lower[j] for j in js]
        top = F(prod(nrs), prod(2 * q - i + j - lower[j] for j in js))
        raw_ratio = F(
            comb(r + i - 1, i) * prod(nrs),
            comb(q, i) * prod(2 * q + r + j - 1 - lower[j] for j in js),
        )
        return top, raw_ratio

    def visit(lower, upper):
        top, raw_ratio = top_bounds(lower)
        if raw_ratio <= 1 or theta * gain(upper) >= top * (1 - 1 / raw_ratio):
            return 1
        need(lower != upper, ("uncovered sector", q, b, r, lower))
        cuts = []
        for j, (lo, hi) in enumerate(zip(lower, upper)):
            if hi > lo:
                m = (lo + hi) // 2
                left = sum(max(0, x - m) for x in upper[j:])
                right = sum(max(0, m + 1 - x) for x in lower[: j + 1])
                cuts.append((min(left, right), left + right, -j, m))
        _, _, jj, m = max(cuts)
        j = -jj
        smaller = upper[:j] + tuple(min(x, m) for x in upper[j:])
        larger = tuple(max(x, m + 1) for x in lower[: j + 1]) + lower[j + 1 :]
        return 1 + visit(lower, smaller) + visit(larger, upper)

    if witness is not None:
        top, raw_ratio = top_bounds(witness)
        return raw_ratio > 1 and theta * gain(witness) < top * (1 - 1 / raw_ratio)
    return visit((0,) * b, (r - 1,) * b)


def check_strips():
    # b denotes an upper bound on the restricted width.  Shorter widths
    # can be padded for the estimates, as proved in the text.
    counts = [strip(q, q, 13) for q in (23, 25, 26)]
    print("Durfee 14: widths 23, 25, 26; enclosure nodes", *counts)
    for q, s, v in (
        (16, 7, 1),
        (17, 8, 1),
        (18, 13, 2),
        (19, 14, 1),
        (20, 13, 4),
        (22, 14, 5),
        (24, 16, 6),
    ):
        need(
            strip(q, q, 13, (v,) * s + (0,) * (q - s)),
            ("marked-price obstruction", q, s, v),
        )
    print("Marked comparison: seven adverse restricted types")


def contents(p):
    return [j - i for i, row in enumerate(p) for j in range(row)]


def cycle_ratio(p, k):
    a = [row + len(p) - i - 1 for i, row in enumerate(p)]
    return sum(
        (
            F(fall(x, k), fall(sum(p), k))
            * prod(F(x - y - k, x - y) for y in a if y != x)
            for x in a
            if x >= k
        ),
        F(0),
    )


def check_order212():
    shapes = []
    for v in parts(16):
        if len(v) > 14:
            continue
        p = tuple(14 + x for x in v + (0,) * (14 - len(v)))
        q, b = p[:2]
        i = 2 * (b // 2)
        if comb(12 + i, i) * comb(q + b - 2, i) <= comb(q, i) * comb(
            2 * q + 13 + b - 2, i
        ):
            continue
        if q == 21 or (q in (15, 17, 19) and b < q):
            continue
        shapes.append(p)
    need(
        Counter(p[0] for p in shapes) == {16: 7, 17: 14, 18: 15, 19: 10, 20: 5, 22: 1},
        "survivor census",
    )
    # These character formulas use the original shape, before restrictions.
    slope = []
    signed = []
    five_support_cost = []
    for shape in shapes:
        n = sum(shape)
        c = contents(shape)
        r2 = F(sum(c), comb(n, 2))
        r3 = F(sum(x * x for x in c) - comb(n, 2), 2 * comb(n, 3))
        need(
            (r2, r3) == (cycle_ratio(shape, 2), cycle_ratio(shape, 3)),
            "class-sum cross-check",
        )
        slope.append(abs(r2) / 2 + 8 * abs(r3) / 3)
        need(r3 < 0, "signed three-cycle estimate")
        signed.append(r2 / 2 + abs(r3) / 3)
        a = tuple(x + len(shape) - i - 1 for i, x in enumerate(shape))
        dim = degree(shape)
        r4, r22, r5, r32 = (
            F(_char_fixed(a, tau), dim) for tau in ((4,), (2, 2), (5,), (3, 2))
        )
        need(
            r4 < 0 < r22 and r32 < 0 < r5 and -r3 / 3 >= 64 * r5 / 5,
            "signed cycle conditions through support five",
        )
        linear = signed[-1] + 7 * abs(r4) / 4 + 15 * r5
        quadratic = r22 / 8 + abs(r32) / 6
        five_support_cost.append(80 * linear + F(64000, 13) * quadratic)
        if shape[0] == 22:
            raw_six = F(0)
            for tau in parts(6):
                if 1 not in tau:
                    count = len(tau)
                    ratio = F(abs(_char_fixed(a, tau)), dim)
                    raw_six += (
                        ratio
                        * 8 ** (6 - 2 * count)
                        * 80**count
                        * factorial(count)
                        / (ztype(tau) * exp_budget(count))
                    )
            need(
                raw_six == F(8732758016, 23591958741),
                "support-six absolute sum",
            )
            need(
                five_support_cost[-1] + raw_six == F(27007938344, 23591958741) > 1,
                "absolute continuation at support six",
            )
    need(min(slope) == F(1033, 67098) > F(1, 80), "absolute two-type cost")
    need(max(signed) == F(2443, 335490) < F(1, 80), "signed two-type cost")
    need(
        max(five_support_cost) == F(27816104, 35908613) < F(31, 40),
        "uniform five-support budget",
    )
    print("Order 212: 52 cores; minimum absolute two-type slope", min(slope))
    print("Order 212: signed fraction through support five", max(five_support_cost))
    return shapes


@lru_cache(maxsize=30000)
def _unitlog(y):
    t = (y - 1) / (y + 1)
    t2 = t * t
    power = t
    v = F(0)
    for j in range(15):
        v += 2 * power / (2 * j + 1)
        power *= t2
    return v, v + 2 * power / (31 * (1 - t2))


GRID = 10**8


@lru_cache(maxsize=30000)
def logs(x):
    x = F(x)
    need(x > 0, "positive log argument")
    k = x.numerator.bit_length() - x.denominator.bit_length()
    y = x / F(2) ** k
    if y < 1:
        y *= 2
        k -= 1
    l, h = _unitlog(y)
    a, b = _unitlog(F(2))
    l += min(k * a, k * b)
    h += max(k * a, k * b)
    return F((l * GRID) // 1, GRID), F(-((-h * GRID) // 1), GRID)


def up(x):
    return logs(x)[1]


def down(x):
    return logs(x)[0]


def sqrt_lo(x, scale=10**7):
    x = F(x)
    return F(isqrt((x.numerator * scale * scale) // x.denominator), scale)


def sqrt_hi(x, scale=10**7):
    y = sqrt_lo(x, scale)
    return y if y * y == x else y + F(1, scale)


def f_up(x):
    if x == 0 or x == 1:
        return F(x)
    need(0 < x < 1, "integral endpoint")
    return 1 + (1 - x) * up(1 - x) / x


def exp_budget(c):
    # L_c >= 1 + 2 sum_{j=1}^{c-1} c!/sqrt((c-j)!(c+j)!).
    if c == 1:
        return F(1)
    if c == 2:
        return F(13, 5)
    return F(73, 20)


def character(p, tau):
    """Murnaghan--Nakayama in shifted row coordinates."""

    @lru_cache(maxsize=None)
    def rec(a, ts):
        if not ts:
            return 1
        k = ts[0]
        v = 0
        for i, x in enumerate(a):
            y = x - k
            if y < 0 or y in a:
                continue
            swaps = sum(y < t < x for t in a)
            b = tuple(sorted(a[:i] + (y,) + a[i + 1 :], reverse=True))
            v += (-1) ** swaps * rec(b, ts[1:])
        return v

    return rec(tuple(x + len(p) - i - 1 for i, x in enumerate(p)), tau)


def ztype(t):
    return prod(j**m * factorial(m) for j, m in Counter(t).items())


def content_polynomial(shape, gap):
    poly = [1]
    for c in contents(shape):
        z = gap * c - c * c
        poly = [a * z + b for a, b in zip(poly + [0], [0] + poly)]
    return poly


def small_rect(N, gapmax, stop=10):
    worst = F(0)
    for gap in range(gapmax + 1):
        total = F(0)
        for k in range(2, stop + 1):
            sub = list(parts(k))
            ds = [degree(p) for p in sub]
            polys = [content_polynomial(p, gap) for p in sub]
            for tau in (v for v in sub if 1 not in v):
                weights = [d * character(p, tau) for d, p in zip(ds, sub)]
                co = [
                    sum(w * vp[j] for w, vp in zip(weights, polys))
                    for j in range(k + 1)
                ]
                need(co[-1] == 0, "regular trace at a derangement")
                bound = F(
                    sum(abs(a) * N**j for j, a in enumerate(co)),
                    factorial(k) * fall(N, k),
                )
                c = len(tau)
                total += (
                    bound
                    * 8 ** (k - 2 * c)
                    * factorial(c)
                    * 80**c
                    / (ztype(tau) * exp_budget(c))
                )
        worst = max(total, worst)
    return worst


def small_box(Q, b):
    N = Q * Q
    # Scaled bounds on the central character sums p1, p2-C(n,2), p3.
    u = b * b
    a = (u - 1) * b
    d = max(F(1, 2), u - F(1, 2) + F(1, 2 * N))
    pad = prod(1 - F(j, N) for j in range(1, 4))
    r2 = 2 * a / (Q * (1 - F(1, N)))
    r3 = 3 * d / (N * pad)
    r4 = 4 * (b**3 + 2 * a) / (Q**3 * pad)
    r22 = 4 * (a * a / N + (F(1, 2) + 3 * d) / N**2) / pad
    return 40 * r2 + F(640, 3) * r3 + 1280 * r4 + F(1600) * r22 / exp_budget(2)


def middle(Q, u, start, cut):
    # Directed decimal rounding avoids storing giant rational products.
    N = Q * Q
    unit = 10**50
    imax = min(N - 1, isqrt(N * cut) + 2)
    env = [unit]
    for i in range(imax):
        fac = 1 + F(i * N, (N - i) ** 2) * u
        env.append(-((-env[-1] * fac.numerator) // fac.denominator))
    grand = F(0)
    for k in range(start, cut + 1):
        d = min(imax, max(k, isqrt((N * k * u.denominator) // u.numerator)))
        A = F(env[d], unit * fall(d, k))
        S = sum(
            (
                F(
                    factorial(c) * 3200**c * 64 ** (k - 2 * c) * comb(k - c - 1, c - 1),
                    1,
                )
                / exp_budget(c) ** 2
                for c in range(1, k // 2 + 1)
            ),
            F(0),
        )
        grand += sqrt_hi(A * S, 10**10)
    return grand


@lru_cache(maxsize=16000)
def _char_fixed(a, t):
    if not t:
        n = sum(a) - len(a) * (len(a) - 1) // 2
        return (
            factorial(n)
            * prod(x - y for j, x in enumerate(a) for y in a[j + 1 :])
            // prod(factorial(x) for x in a)
        )
    v = 0
    for i, x in enumerate(a):
        y = x - t[0]
        if y >= 0 and y not in a:
            b = tuple(sorted(a[:i] + (y,) + a[i + 1 :], reverse=True))
            v += (-1) ** sum(y < z < x for z in a) * _char_fixed(b, t[1:])
    return v


def fixed_support(shapes, cut):
    vals = {t: F(0) for k in range(2, cut + 1) for t in parts(k) if 1 not in t}
    for p in shapes:
        _char_fixed.cache_clear()
        a = tuple(x + len(p) - j - 1 for j, x in enumerate(p))
        f = _char_fixed(a, ())
        for t, current in vals.items():
            vals[t] = max(current, F(abs(_char_fixed(a, t)), f))
    _char_fixed.cache_clear()
    return vals


def norm212(shapes):
    n = 212
    lim = F(factorial(n), min(degree(p) for p in shapes) ** 2)
    L = [F(1)]
    for j in range(n):
        L.append(min(lim, L[-1] * (1 + F(j * 21**2, (n - j) ** 2))))
    out = [F(1), F(0)]
    for k in range(2, n + 1):
        # The minimum can also use the full-group norm at d=n.
        out.append(min(L[d] / fall(d, k) for d in range(k, n + 1)))
    return out


def ball_cost(T, Lmax, vals, ak):
    # Return an upper coefficient in I <= 1+cost*D, for 0<=D<=T^2.
    cut = max(map(sum, vals))
    total = sum(
        (
            val
            / ztype(t)
            * min(T, Lmax) ** (sum(t) - 2 * len(t))
            * T ** (2 * len(t) - 2)
            for t, val in vals.items()
        ),
        F(0),
    )
    power = [F(1), F(0)]
    tail_sum = F(0)
    for k in range(2, len(ak)):
        tail_sum = power[k - 2] + min(T, Lmax) ** 2 * tail_sum
        power.append(T**4 * tail_sum / k)
        if k > cut:
            # Round the whole coefficient rather than its tiny square-root factor.
            total += sqrt_hi(ak[k] * power[k] / T**4, 10**12)
    return total


def color_gain(T, m):
    w = T / m
    if w >= 1:
        return F(0)
    B = (
        sum((w ** (j - 2) / j for j in range(3, 21)), F(0)) + w**19 / (21 * (1 - w))
    ) / m
    return (F(1, 2 * m) - B) / (1 + B * T * T)


def transfer_excess(radius, delta):
    # Minimize g(t)+(1-log 2)*radius^2/t^2 on [1,infinity).
    u = (1 + sqrt_lo(1 + 8 * (1 - up(2)) * radius**2)) / 2
    t = 1 + radius**2
    need(
        delta <= min(down(t) + 1 / t - 1, down(u) + 1 / (2 * u) - F(1, 2)),
        ("normalized Frobenius transfer", radius, delta),
    )


def general_balls():
    C = F(33, 10)
    u = C * C
    a = F(83, 100)
    need(
        (C + 1) ** 2 < 27 * a * a and F(27183, 10000) * (C + 2) ** 3 < 5 * 27 * C,
        "content and hook bounds",
    )
    rows = (
        (14, F(1), 3, F(19, 100)),
        (25, F(7, 4), 5, F(42, 100)),
        (30, F(2), 5, F(49, 100)),
        (50, F(11, 4), 8, F(68, 100)),
        (70, F(15, 4), 11, F(89, 100)),
        (100, F(19, 4), 14, F(106, 100)),
        (110, F(5), 15, F(11, 10)),
    )

    def pad_size(k, endpoint):
        return max(k, isqrt(k * endpoint * u.denominator // u.numerator))

    for Q, T, m, delta in rows:
        N = Q * Q
        cut = 64 * T * T
        need(
            cut.denominator == 1 and cut < N and 75 * T * T / N <= F(16, 25),
            "geometric tail prerequisites",
        )
        cut = int(cut)
        b = F(1, 6) + C * (C + 1) / 8 - F(1, 2) + F(1, 2 * N)
        need(b >= F(1, 2), "second moment range")
        pad = prod(1 - F(j, N) for j in range(1, 4))
        r2 = 2 * a / (Q * (1 - F(1, N)))
        r3 = 3 * b / (N * pad)
        r4 = 4 * u * a / (Q**3 * pad)
        r22 = 4 * (a * a / N + (F(1, 2) + 3 * b) / N**2) / pad
        cost = r2 / 2 + T * r3 / 3 + T * T * (r4 / 4 + r22 / 8)
        scale = 10**50
        norms = [scale]
        for j in range(pad_size(cut, N)):
            factor = 1 + u * F(j * N, (N - j) ** 2)
            norms.append(-((-norms[-1] * factor.numerator) // factor.denominator))
        for k in range(5, cut + 1):
            d = pad_size(k, N)
            charge = sqrt_hi(
                F(3 * norms[d], 8 * scale * fall(d, k)) * T ** (2 * k - 4), 10**12
            )
            if k <= 18:
                pools = {}
                best = F(1)
                for ell in range(2, k):
                    inv = F(ell, N - k)
                    best = min(best, (inv + r3) * min(1, C * Q * inv) ** (ell - 2))
                    pools[ell] = best
                pooled = sum(
                    (pools[k - len(t)] / ztype(t) for t in parts(k) if 1 not in t), F(0)
                )
                charge = min(charge, T ** (k - 2) * pooled)
            cost += charge
        cost += 5 * F(4, 5) ** (cut + 1) / T**2
        need(cost < color_gain(T, m), ("all-shape Frobenius ball", N, T))
        transfer_excess(T, delta)
        start = "all orders (arithmetic from 196)" if N == 196 else N
        print("All-shape Frobenius and excess:", start, T, delta)


def alpha_bands():
    # Integer endpoints on a fixed lattice; the last endpoint is exactly one.
    den = 1000000
    a, b = 0, 100
    while a < den:
        yield F(a, den), F(b, den)
        a, b = b, min(den, (106 * b + 99) // 100, b + 15000)


def norm_band(Q, u, gap, a, b, s):
    N = Q * Q
    y = sqrt_hi(b)
    err = 1 / sqrt_lo(N * s)
    cols = []
    for t in map(
        F, ("0.48", "0.6", "0.72", "0.82", "0.9", "1", "1.1", "1.25", "1.45", "1.7")
    ):
        if t >= y and t * y < 1:
            cols.append(
                u * t * (t + err) / (2 * (1 - t * y) ** 2) - down(t) + f_up(y / t)
            )
    C0 = 1 + (up(u) if gap is None else up((5 + F(gap * gap + 1, N)) / 6))
    if a:
        for t in map(
            F,
            (
                "1",
                "1.05",
                "1.1",
                "1.2",
                "1.33",
                "1.5",
                "1.75",
                "2",
                "2.5",
                "3",
                "4",
                "5",
                "7",
                "10",
                "15",
            ),
        ):
            z = t * b + F(1, N)
            if z >= 1:
                continue
            mean = (
                1
                + min(0, u - 2) * t * a / 2
                + max(0, u - 2) * z / 2
                + z * z / 3
                + max(0, 2 - u) / (2 * N)
            )
            h = up(mean) + 2 * f_up(z)
            if gap is not None:
                h = min(h, f_up(z) + up(1 + F(gap * gap, 4 * N)))
            cols.append((t + 1 / s) * h - down(t) - down(a) / 2 + f_up(1 / t))
        cols.append(C0 / a + up(b) / 2 + f_up(b))
    return min(cols)


def tail(Q, u, gap, cut):
    ps = [F(j, 64) for j in range(65)]
    vs = list(
        map(
            F,
            (
                ".002",
                ".01",
                ".03",
                ".07",
                ".12",
                ".20",
                ".28",
                ".36",
                ".45",
                ".55",
                ".66",
                ".76",
                ".85",
                ".92",
                ".98",
                ".999",
            ),
        )
    )
    # Every entry is an upper bound on its logarithmic factor.
    radii = [
        (-down(v), (up(F(1, 2) + v / 3 + v * v / (4 * (1 - v))) - down(2) - 1) / 2)
        for v in vs
    ]
    plog = {p: p * up(p) / 2 if p else F(0) for p in ps}
    base = up(F(80, Q))
    nz = 0
    for a, b in alpha_bands():
        s = max(F(cut), a * Q * Q)
        lc = norm_band(Q, u, gap, a, b, s)
        delay = up(F(64, Q)) - down(s) / 2
        needed = -80 / s - lc
        for lo, hi in zip(ps, ps[1:]):
            loss = F(0)
            if a * lo and lo * s >= 40:
                f = F(7, 40) / (a * lo)
                if f <= F(94, 100):
                    loss = up(f) + 1 - f
            success = False
            for vpart, hpart in radii:
                c1 = delay + vpart
                c2 = base + hpart + loss
                if all((1 - p) * c1 + p * c2 + plog[p] <= needed for p in (lo, hi)):
                    success = True
                    break
            need(success, ("large support band", Q, a, b, lo, hi))
        nz += 1
    # e^40 by a positive partial sum.
    exp40 = sum(F(40**j, factorial(j)) for j in range(100))
    big = F(nz) * 4 * Q**4 * (1 + F(Q * Q, 20)) / exp40
    need(big < F(1, 100), "sum of all support tails")
    return nz


def direct_bridges():
    for Q, b, gap in ((75, None, 6), (95, F(26, 25), None), (110, F(11, 10), None)):
        if gap is not None:
            # w=(sqrt(t^2+4n)+t)/2.  This rational check gives w^2 <= u n.
            u = F(11, 10)
            need(1 + F(gap, Q) * sqrt_hi(u) <= u, "rectangular side bound")
            low = small_rect(Q * Q, gap)
            start = 11
        else:
            u = b * b
            low = small_box(Q, b)
            start = 5
        mid = middle(Q, u, start, 240)
        need(low + mid + F(1, 100) < 1, ("small/medium supports", Q))
        nb = tail(Q, u, gap, 240)
        print(
            "Direct character bridge",
            Q * Q,
            "bands",
            nb,
            "small+middle <",
            (-((-(low + mid)) * 1000 // 1)),
            "/ 1000",
        )


def rank_bridges():
    # Rational endpoint checks for the scaled ellipsoid comparison.
    ehi = F(27183, 10000)
    e10 = sum((F(1, factorial(j)) for j in range(11)), F(0))
    need(e10 + F(12, 11 * factorial(11)) < ehi, "Euler upper bound")
    H = sum((F(1, j) for j in range(1, 1025)), F(0))
    gamma = F(2311, 4000)
    need(H - down(1024) < gamma, "harmonic upper bound")
    C = F(33, 10)

    def column_bound(x, p):
        return sum((F(p - j, p) * up(1 + x / j) for j in range(1, p)), F(0))

    for alpha, t, p in ((F(1, 5), 52, 12), (F(1, 4), 70, 11), (F(1, 3), 120, 10)):
        N = t * t
        c = F(1, 1000) * ((alpha - F(1, N)) * (F(p) / ehi - 1) * 1000 // 1)
        need(0 < c <= 1 and ehi * (1 + c / (alpha - F(1, N))) <= p, "OU exponent")

        low = (1 + alpha - F(1, N)) * down(1 + 1 / alpha) - 1 - gamma
        # 0.55 lies below 1/sqrt(3.3).
        margin = F(1)
        for j in range(275, 500):
            a, b = F(j, 500), F(j + 1, 500)
            cap = (
                b
                * (
                    column_bound(b * t, p)
                    + (C - 1) * column_bound((1 / a - a) * t / (C - 1), p)
                )
                / t
            )
            margin = min(margin, low - cap - (c - 1 - down(c)))
        need(margin > 0, ("rank bridge", alpha, margin))
        print("Rank bridge", alpha, "from", N, "p", p, "c", c)


def sixth_and_square():
    n = 10000
    p = (100,) * 100
    total = sum(abs(cycle_ratio(p, k)) * F(8 ** (k - 2), k) for k in range(5, 61))
    need(total < F(1, 400000), "single-cycle sum at order 10000")
    vals = {}
    for t in (v for v in parts(6) if 1 not in v):
        numerator = sum(
            degree(mu) * character(mu, t) * prod(n - c * c for c in contents(mu))
            for mu in parts(6)
        )
        vals[t] = F(numerator, factorial(6) * fall(n, 6))
    need(vals[(6,)] == vals[(2, 2, 2)] == 0, "self-conjugacy parity")
    need(
        vals[(4, 2)] == F(-4, 499500154985) and vals[(3, 3)] == F(9991, 999000309970),
        "six-point exact rectangular characters",
    )
    print(
        "100 by 100, sixth support", *(str(t) + "=" + str(v) for t, v in vals.items())
    )


def spectral_floor(shapes, T):
    n = 212
    f = min(degree(p) for p in shapes)
    d = F(4, 7)
    s = 1 - d
    S = F(0)
    for m in range(2, 147):
        share = F(fall(144, m - 2) * 27**2, fall(n, m)) * F(196, 144) ** (m - 2)
        S += share * F(comb(n, m), comb(n, 2)) * s ** (m - 2) * d ** (n - m)
    need(S * T * T / 2 > s**n * F(factorial(n), f * f), "spectral floor 4/7")


def check_block_obstruction():
    # A dense rank-one block gives an exact obstruction to unit-diagonal transfer.
    m = 12
    tau = F(m + 1, 2)
    need(F(2, m + 1) ** m * factorial(m) < 1, "ellipsoidal permanent obstruction")
    d_hi = (m - 1) * (1 - down(2)) + up(tau) + 1 / tau - 1
    need(d_hi < F(212, 40), "small relative excess witness")


def self_tests():
    node = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    need(not any(isinstance(x, ast.Assert) for x in ast.walk(node)), "AST verification")
    for k in range(2, 8):
        for t in parts(k):
            need(
                sum(degree(p) * character(p, t) for p in parts(k))
                == (factorial(k) if len(t) == k else 0),
                "regular representation",
            )
    # Check the falling-power determinant expansion at an arbitrary point.
    for q in range(3, 8):
        for i in (q - 1, q):
            xx = [2 * q - i + j - (i - j) // 3 for j in range(i)]
            a = [1] + [0] * i
            for v, x in enumerate(xx, 1):
                for d in range(v, 0, -1):
                    a[d] = (x + d) * a[d] + d * a[d - 1]
                a[0] *= x
            for s in range(i + 3):
                need(
                    sum(comb(s, j) * a[j] for j in range(min(s, i) + 1))
                    == prod(s + x for x in xx),
                    "Newton differences",
                )
    need(
        (1 + 2 * sqrt_lo(F(2, 3))) >= F(13, 5)
        and (1 + 2 * sqrt_lo(F(3, 4)) + 2 * sqrt_lo(F(3, 10))) >= F(73, 20),
        "symmetric exponential terms",
    )


def balls212(shapes):
    vals = fixed_support(shapes, 18)
    ak = norm212(shapes)
    t = F(19, 5)
    cost = ball_cost(t, t, vals, ak)
    gain = color_gain(t, 11)
    need(cost < gain, ("order-212 Frobenius ball", cost, gain))
    t2 = F(13, 2)
    cost2 = ball_cost(t2, F(2), vals, ak)
    H = F(0)
    for j in range(200):
        lo, hi = F(j, 600), F(j + 1, 600)
        H += (hi - lo) * lo * (1 - 3 * hi) / ((1 - lo) * (1 - lo + 3 * hi * hi))
    need(cost2 < F(23, 1000) < H, "diameter-two ball")
    spectral_floor(shapes, t)
    transfer_excess(t, F(9, 10))
    check_block_obstruction()
    print(
        "Order 212: F <= 19/5; diameter <= 2 and F <= 13/2; floor 4/7; excess <= 9/10"
    )


def main():
    self_tests()
    check_strips()
    shapes = check_order212()
    balls212(shapes)
    general_balls()
    direct_bridges()
    rank_bridges()
    sixth_and_square()
    print("PASS")


if __name__ == "__main__":
    main()
