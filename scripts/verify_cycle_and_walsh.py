#!/usr/bin/env python3
"""Rational certificates for ordinary immanants on the exact core. Python 3 stdlib."""

from fractions import Fraction as Q
from functools import lru_cache
from itertools import permutations
from math import factorial, isqrt


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


SCALE = 10**10
ZERO, ONE = Q(0), Q(1)


def down(x):
    return Q((x * SCALE).__floor__(), SCALE)


def up(x):
    return -down(-x)


def root(x, m=2):
    """Upper dyadic-decimal grid bound, checked entirely with integers."""
    x = Q(x)
    check(x >= 0, "negative radicand")
    a = (x.numerator * SCALE**m) // x.denominator
    if m == 2:
        r = isqrt(a)
    elif m == 6:
        y = isqrt(a)
        low, high = 0, 1 << ((y.bit_length() + 2) // 3)
        while high - low > 1:
            mid = (low + high) // 2
            if mid**3 <= y:
                low = mid
            else:
                high = mid
        r = high if high**3 <= y else low
    elif m == 4:
        r = isqrt(isqrt(a))
    else:
        raise RuntimeError("unsupported root")
    return Q(r + (r**m * x.denominator < x.numerator * SCALE**m), SCALE)


@lru_cache(maxsize=1025)
def mant(x):
    y = (x - 1) / (x + 1)
    term, total = y, ZERO
    for j in range(14):
        total += 2 * term / (2 * j + 1)
        term *= y * y
    return down(total), up(total + 2 * term / (29 * (1 - y * y)))


LOG2 = mant(Q(2))


@lru_cache(maxsize=12000)
def log_interval(x):
    x = Q(x)
    check(x > 0, "log domain")
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if Q(2) ** e > x:
        e -= 1
    # Cache the atanh series on a short grid. On the remaining interval
    # the alternating log(1+t) series brackets the answer in four/five terms.
    v = x / Q(2) ** e
    grid = Q((1024 * v).__floor__(), 1024)
    left, right = mant(grid)
    t = v / grid - 1
    t_lo, t_hi = down(t), up(t)

    def four(t):
        return t - t * t / 2 + t**3 / 3 - t**4 / 4

    a = down(left + four(t_lo))
    b = up(right + four(t_hi) + t_hi**5 / 5)
    lower, upper = LOG2 if e >= 0 else LOG2[::-1]
    return a + e * lower, b + e * upper


def lo(x):
    return log_interval(Q(x))[0]


def hi(x):
    return log_interval(Q(x))[1]


@lru_cache(maxsize=4000)
def exp_upper(x):
    x = Q(x)
    check(0 <= x <= 20, "exponential domain")
    m = max(1, x.__ceil__())
    y = x / m
    s = t = ONE
    for j in range(1, 16):
        t *= y / j
        s += t
    return up((s + t * y / (16 * (1 - y / 17))) ** m)


def series(x, lower=False):
    """H(x) = sum_{r>=0} x^r/(r+2)."""
    check(0 <= x < 1, "cycle series radius")
    if x < Q(1, 16):
        s = sum((x**j / (j + 2) for j in range(10)), ZERO)
        return down(s) if lower else up(s + x**10 / (12 * (1 - x)))
    value = -(hi(1 - x) if lower else lo(1 - x)) - x
    return down(value / (x * x)) if lower else up(value / (x * x))


def fall_loss(z):
    """Integral upper bound for -mean log of falling-factorial factors."""
    check(0 <= z <= 1, "falling factorial domain")
    if z == 1:
        return ONE
    if z <= Q(1, 20):
        return up(z / 2 + z * z / (6 * (1 - z)))
    return up(1 + (1 - z) * hi(1 - z) / z)


FULL = (Q(1, 2), ONE)


@lru_cache(maxsize=32)
def shape_constants(box):
    lower, upper = box
    bins = [
        (Q(i, 100), Q(i + 1, 100))
        for i in range(50, 100)
        if Q(i, 100) < upper and Q(i + 1, 100) > lower
    ]
    row = min(Q(216, 100), max(5 * t - 4 * s**3 for s, t in bins))
    second = min(Q(13, 5), max((1 / s + 13 * t - 8 * s**3) / 3 for s, t in bins))
    third = min(Q(81, 7), max(36 * t * t - 28 * s**4 for s, t in bins))
    return bins, row, second, third


def schur_cap(q, K, beta, box):
    # Unit n=Q^2 scale. n=(q*u)^2, K<=K0*u^(1/7), beta>=beta0/u^(1/7).
    rho = 4 * box[1] * K / (q - 1)
    check(rho < 1, "unshifted flag branch in the threshold certificate")
    # sum(contents)/n <= (5/2)*q*b*(1-b^2); b=h/sqrt(n).
    intercept = max(
        t * (1 + (hi(q) - lo(s)) / 2) + Q(5, 2) * t * (1 - s * s)
        for s, t in shape_constants(box)[0]
    )
    slope = shape_constants(box)[1] * series(rho) / (q * (1 - Q(1, q)) ** 2)
    check(slope < beta and intercept * Q(5, 14) >= Q(1, 2), "flag crossover")
    return up(q * intercept / (beta - slope))


def finite_sums(x, J):
    # Outward Horner evaluation of H_J and sum_{j=2}^J x^(j-2).
    lower = upper = gl = gu = ZERO
    for j in range(J, 1, -1):
        lower = down(Q(1, j) + x * lower)
        upper = up(Q(1, j) + x * upper)
        gl = down(1 + x * gl)
        gu = up(1 + x * gu)
    return lower, upper, gl, gu


def small_support(q, K, J, box):
    # Good set has probability >= 1-3 exp(-4); its mean Euclidean distance
    # in complex Hilbert-Schmidt units is at most one.
    a = root(shape_constants(box)[2] * q**3, 4) + 2
    g = Q(291, 100) * root(q) + 2 * root(2 * (1 + hi(q))) + 2
    g = min(g, 3 * root(box[1] * q) + 2 * root(1 + hi(q)) + 2)
    # (J!)^(1/(2J)) <= sqrt(J/e)*exp((1+log J)/(2J)).
    inverse_e = Q(367880, 1000000)
    t = 1 + root(J * inverse_e) * exp_upper((1 + hi(J)) / (2 * J))
    # Use d_0 <= q^2 sqrt(1-J/q^2).
    d = q * q * (ONE / root(ONE / (1 - Q(J, q * q))))
    L = K + 1
    y0, y1 = L * g * g / d, L * (g + t) ** 2 / d
    h0l, h0u, gl, gu = finite_sums(y0, J)
    h1 = finite_sums(y1, J)[1]
    a6 = root(shape_constants(box)[3] * q**4 + q * q, 6) + 2
    c = min(a**4, a6**6 / g**2) - g**4
    linear = 2 * (min(a * a * g, a6**3) - g**3) * t
    V = (
        (a**4 - g**4) / 2
        + c * ((h0l if c < 0 else h0u) - Q(1, 2))
        + linear * (gl if linear < 0 else gu)
        + (g + t) ** 4 * h1
    ) / d**2
    return up(V)


def shape_bands():
    a = ZERO
    b = Q(1, 100000)
    while True:
        yield a, b
        if b == 1:
            return
        a, b = b, min(ONE, b * Q(21, 20))


@lru_cache(maxsize=12000)
def plus_integral(x):
    if x < Q(1, 50):
        return up(x / 2)
    return up((1 + x) * hi(1 + x) / x - 1)


@lru_cache(maxsize=12000)
def jm_integral(x, m):
    return plus_integral(m * x) + plus_integral(x / m) + 2 * fall_loss(x)


@lru_cache(maxsize=16000)
def core_jm(x, box):
    low, h = box
    value = jm_integral(x, 16 * h * h - 2)
    excess = 1 - low**2
    # Contents of the i removed boxes, and the central sum over cross transpositions.
    for y in (ONE, Q(3, 2), Q(2), Q(5, 2), Q(3)):
        A, B = Q(11, 2) + 3 * y, (4 - y) ** 2 / 2
        if (16 - A) * x <= B * excess:
            continue
        value = min(
            value,
            hi(1 + h * h * B * excess + (h * h * A - 2) * x / 2 + x * x / 3)
            + 2 * fall_loss(x),
        )
    return value


@lru_cache(maxsize=4000)
def norm_log(q, J, a, b, box):
    """log upper bound on sqrt(k*n) times A_k^(1/k) on a<=k/n<=b."""
    n0 = q * q
    h = box[1]
    s = max(Q(J), a * n0)
    rb = root(b)
    # k >= s for all u >= 1 (and k >= s*u^2 when a*n0 >= J, checked in the quadratic branch), n = q^2*u^2. Pad to ceil(t sqrt(kn)).
    choices = []
    for t in (
        Q(1, 4),
        Q(27, 100),
        Q(3, 10),
        Q(7, 20),
        Q(2, 5),
        Q(1, 2),
        Q(3, 5),
        Q(3, 4),
        ONE,
    ):
        if t < rb or t * rb >= 1:
            continue
        # L_d <= exp(8 n d(d-1)/(n-d+1)^2). Ceil costs at most 1 in d.
        delta = (
            ONE / (q * root(s))
            if root(s) ** 2 == s
            else ONE / (q * (root(s) - Q(1, SCALE)))
        )
        log_L_over_k = 8 * h * h * t * (t + delta) / (1 - t * rb) ** 2
        choices.append(log_L_over_k - lo(t) + fall_loss(rb / t))
    if a:
        for T in (
            ONE,
            Q(11, 10),
            Q(5, 4),
            Q(3, 2),
            Q(7, 4),
            Q(2),
            Q(5, 2),
            Q(3),
            Q(4),
            Q(5),
            Q(7),
            Q(10),
            Q(15),
            Q(22),
            Q(32),
        ):
            if T * b + Q(1, n0) >= 1:
                continue
            log_L = core_jm(T * b + Q(1, n0), box)
            choices.append((T + 1 / s) * log_L - lo(T) - lo(a) / 2 + fall_loss(1 / T))
        # Unpadded JM product, using Jensen for log(1+15i/n).
        jm = core_jm(b, box)
        # OO Cauchy product, same integral for the denominator.
        oo = hi((1 + h * h / 2) ** 2 + Q(25, 2) * h * h * b) + 2 * fall_loss(b)
        # L_k<= n!/(f^lambda)^2 <= (2e)^n, via the baseline core hook bound.
        choices.append(1 - lo(a) / 2 + min(jm, oo, (1 + hi(2)) / a))
    check(bool(choices), "no character bound on support band")
    return up(min(choices)), s


RHOS = tuple(
    Q(v, 100) for v in (101, 102, 104, 107, 110, 115, 122, 130, 145, 160, 180, 210)
)


@lru_cache(maxsize=64)
def hlog(v):
    return hi(series(v) / 2) - 1


def cycle_profile(q, K, beta, D, a, logC, s, count, share):
    # p=2c/k. For fixed v the logarithmic rate is convex in p.
    delta = up((2 * (hi(8 * count / share) + 3 * hi(s) + 2)) / s)
    if delta * s < 8 or hi(4 * s * s * (1 + 4 / delta) * count / share) > delta * s / 2:
        return False
    long = hi((K + 1) ** 2 / (q * (root(s) - Q(1, SCALE))))
    short = -lo(beta * q)
    for i in range(16):
        p0, p1 = Q(i, 16), Q(i + 1, 16)
        refund = ZERO
        if p0 and a and p0 * s >= 20:
            f = max(Q(1, 4), 2 * beta * D / (a * q * q * p0))
            if f <= Q(9, 10):
                refund = min(ZERO, hi(f) + 1 - f)

        def rate(p, v):
            if p == 0:
                return logC + long - lo(v)
            return (
                logC
                + (1 - p) * (long - lo(v))
                + p * (short + refund + (hi(p) + hlog(v)) / 2)
            )

        for v in map(
            Q,
            (
                "0.995",
                "0.98",
                "0.94",
                "0.88",
                "0.8",
                "0.7",
                "0.6",
                "0.5",
                "0.4",
                "0.3",
                "0.2",
                "0.1",
                "0.05",
            ),
        ):
            if max(rate(p0, v), rate(p1, v)) <= -delta:
                break
        else:
            return False
    return True


def energy_intervals(q, K, beta, D, a, logC, s, count, share):
    if not a:
        return False
    C = exp_upper(logC)

    def lower_root(x):
        return root(x) - Q(1, SCALE)

    z0 = (K + 1) ** 2 * C / (q * lower_root(s))
    maximum = up(beta * D / (a * q * q))
    if maximum > 8:
        return False
    # w<=4 and z<=.99. H(.99)<4; account for all k with one uniform prefactor.
    pref = 8 * C * (D + 1 / beta) / (q * lower_root(a * q * q))
    delta = up((hi((1 + s) * count * pref / share) + 2) / s)
    if delta * s < 1 or hi((1 + 1 / delta) * count * pref / share) > delta * s:
        return False
    options = []
    for den, num in [(20, i) for i in range(3, 51)] + [(1, i) for i in (3, 4)]:
        w = Q(num, den)
        if w * z0 >= Q(99, 100):
            continue
        c = up(C * C * w * w * series(w * z0) / (2 * (beta * q) ** 2))
        options.append((-lo(w) / 2, c))
    for i in range(40):
        left, right = maximum * i / 40, maximum * (i + 1) / 40
        if not any(
            A + max(c * left * left - left, c * right * right - right) <= -delta
            for A, c in options
        ):
            return False
    return True


def large_band(q, K, beta, D, J, a, b, count, share, box):
    logC, s = norm_log(q, J, a, b, box)
    base = up(ONE / (q * (root(s) - Q(1, SCALE))) * exp_upper(logC))
    for rho in RHOS:
        x = up(base * rho * rho)
        z = x * (K + 1) ** 2
        if z >= 1:
            break
        H = series(z)
        # Compare directly with the permanent coefficient for each cycle count c.
        # From k'<=k, k x_actual^2 <= C^2 rho^4/n.
        theta = up(
            exp_upper(2 * logC)
            * rho**4
            * H
            * Q(367880, 1000000)
            / (2 * (q * beta) ** 2)
        )
        if theta < 1 and s * lo(rho) > 1:
            # c! <= e*c*(c/e)^c: sum_{c>=1} e*c*theta^c = e theta/(1-theta)^2.
            pref = count / share * rho / (rho - 1) * root(3 * theta) / (1 - theta)
            if s * lo(rho) >= hi(pref):
                return "energy-free"
        # Alternative for high cycle counts: retain the Frobenius cutoff.
        pref = count / share * rho / (rho - 1) * x * root(H) * (D + 1 / beta)
        penalty = max(ZERO, H * (x * D) ** 2 / 2 - beta * D)
        if a * q * q >= J and s * lo(rho) >= hi(pref) + penalty:
            return "flag"
    if energy_intervals(q, K, beta, D, a, logC, s, count, share):
        return "energy intervals"
    if cycle_profile(q, K, beta, D, a, logC, s, count, share):
        return "cycle counts"
    return None


def certify(q, K, beta, J, box=FULL):
    check(0 < J < q * q and K >= 1 and beta > 0, "parameters")
    D = schur_cap(q, K, beta, box)
    low = small_support(q, K, J, box)
    if low >= beta:
        return False, ("low", low, beta)
    share = down(1 - low / beta)
    bands = list(shape_bands())
    used = {"energy-free": 0, "flag": 0, "cycle counts": 0, "energy intervals": 0}
    for a, b in bands:
        mode = large_band(q, K, beta, D, J, a, b, len(bands), share, box)
        if mode is None:
            return False, ("tail", a, b)
        used[mode] += 1
    return True, (low, beta, D, used)


def parts(n, cap=None):
    if n == 0:
        yield ()
        return
    for a in range(min(n, cap if cap is not None else n), 0, -1):
        for b in parts(n - a, a):
            yield (a,) + b


def remove_box(lam):
    for i, x in enumerate(lam):
        if i + 1 == len(lam) or x > lam[i + 1]:
            yield tuple(v for v in lam[:i] + (x - 1,) + lam[i + 1 :] if v)


def contains(lam, mu):
    return len(lam) >= len(mu) and all(x >= y for x, y in zip(lam, mu))


@lru_cache(maxsize=12000)
def skew(lam, mu):
    if not contains(lam, mu):
        return 0
    if lam == mu:
        return 1
    return sum(skew(r, mu) for r in remove_box(lam))


def centralizer(tau):
    from collections import Counter

    z = 1
    for j, m in Counter(tau).items():
        z *= j**m * factorial(m)
    return z


def cycles(p):
    seen = set()
    out = []
    for i in range(len(p)):
        if i in seen:
            continue
        seq = []
        while i not in seen:
            seen.add(i)
            seq.append(i)
            i = p[i]
        out.append(seq)
    return out


@lru_cache(maxsize=12000)
def character(lam, tau):
    """Frobenius alternant with independent power-sum multiplication."""
    h = len(lam)
    caps = tuple(lam[i] + h - i - 1 for i in range(h))
    d = {}
    for perm in permutations(range(h)):
        inv = sum(1 for i in range(h) for j in range(i) if perm[j] > perm[i])
        ex = tuple(h - p - 1 for p in perm)
        if all(x <= y for x, y in zip(ex, caps)):
            d[ex] = (-1) ** inv
    for length in tau:
        nd = {}
        for ex, v in d.items():
            for i in range(h):
                if ex[i] + length <= caps[i]:
                    key = ex[:i] + (ex[i] + length,) + ex[i + 1 :]
                    nd[key] = nd.get(key, 0) + v
        d = nd
    return d.get(caps, 0)


def char_tests():
    from math import comb

    cases = 0
    for lam in ((2, 2), (3, 2), (3, 3), (3, 3, 3), (6, 3, 3), (5, 5, 4), (7, 4, 4, 4)):
        n = sum(lam)
        H = max(lam[0], len(lam)) - 1
        f = skew(lam, ())
        dims = []
        for d in range(min(n, 7) + 1):
            norm = sum((Q(skew(lam, mu), f) ** 2 for mu in parts(d)), ZERO)
            L = factorial(d) * norm
            exact = sum(
                (
                    Q(character(lam, mu + (1,) * (n - d)), f) ** 2 / centralizer(mu)
                    for mu in parts(d)
                ),
                ZERO,
            )
            check(norm == exact, "branching versus Frobenius character")
            if d:
                i = d - 1
                for y in (ONE, Q(3, 2), Q(2), Q(5, 2), Q(3), Q(4)):
                    h = len(lam)
                    A, B = Q(11, 2) + 3 * y, (4 - y) ** 2 / 2
                    bound = 1 + h * h * (A * i + B * (n - h * h)) / (n - i) ** 2
                    check(L <= dims[-1] * bound, "cross-transposition spectrum")
                check(
                    L <= dims[-1] * (1 + Q((d - 1) * H * H, (n - d + 1) ** 2)),
                    "JM step",
                )
            dims.append(L)
            h = len(lam)
            S = n + Q(h * (h - 1), 2)
            M = lam[0] + h - 1
            oo = ONE
            for i in range(d):
                oo *= (S * S + i * M * M) / (n - i) ** 2
            check(L <= oo, "OO product")
            for k in range(2, d + 1):
                actual = sum(
                    (
                        Q(character(lam, mu + (1,) * (n - k)), f) ** 2 / centralizer(mu)
                        for mu in parts(k)
                        if 1 not in mu
                    ),
                    ZERO,
                )
                fd = sum(
                    (-1) ** (k - j) * comb(k, j) * dims[j] for j in range(k + 1)
                ) / factorial(k)
                check(
                    actual == fd and actual * factorial(d) / factorial(d - k) <= L,
                    "exact move-k norm",
                )
            cases += 1
    return cases


def gm(x, y):
    return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def gz(x):
    return (x[0], -x[1])


def mm(A, B):
    C = []
    for row in A:
        out = []
        for col in zip(*B):
            terms = [gm(a, b) for a, b in zip(row, col)]
            out.append((sum(z[0] for z in terms), sum(z[1] for z in terms)))
        C.append(out)
    return C


def positive_definite(M):
    # Fraction LDL via successively taking Schur complements.
    a = [list(map(Q, row)) for row in M]
    for i in range(len(a)):
        pivot = a[i][i]
        if pivot <= 0:
            return False
        for j in range(i + 1, len(a)):
            fac = a[j][i] / pivot
            for k in range(j, len(a)):
                a[j][k] -= fac * a[k][i]
                a[k][j] = a[j][k]
    return True


def endpoint(A, sign):
    n = len(A)
    r = [[Q(0)] * (2 * n) for _ in range(2 * n)]
    for i in range(n):
        for j, (x, y) in enumerate(A[i]):
            r[i][j] = r[i + n][j + n] = sign * x
            r[i][j + n] = -sign * y
            r[i + n][j] = sign * y

    def inside(v):
        return positive_definite(
            [[v * (i == j) - r[i][j] for j in range(2 * n)] for i in range(2 * n)]
        )

    lower = ZERO
    h = 1 + max(sum(abs(x) + abs(y) for x, y in row) for row in A)
    check(inside(h), "initial spectral bracket")
    for _ in range(11):
        m = (lower + h) / 2
        if inside(m):
            h = m
        else:
            lower = m
    return h


def sums_by_type(A):
    n = len(A)
    sums = {}
    for p in permutations(range(n)):
        product = (1, 0)
        for i, j in enumerate(p):
            if i != j:
                product = gm(product, A[i][j])
                if product == (0, 0):
                    break
        if product != (0, 0):
            tau = tuple(sorted((len(c) for c in cycles(p) if len(c) > 1), reverse=True))
            a, b = sums.get(tau, (0, 0))
            sums[tau] = (a + product[0], b + product[1])
    return sums


def matrix_tests():
    from random import Random

    rng = Random(3131987)
    cases = 0
    for m, n in enumerate((5, 6, 6, 7, 7, 7, 8, 8, 8)):
        A = [[(0, 0) for _ in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(i):
                if m == 0:
                    z = (1, 0)
                elif m in (1, 2):
                    z = (rng.choice((-1, 1)), 0)
                elif m == 3:
                    z = (0, rng.choice((-1, 1)))
                else:
                    z = (rng.randrange(-2, 3), rng.randrange(-2, 3))
                A[i][j], A[j][i] = z, gz(z)
        # A/scale has I+A/scale positive definite, certified by the lower bracket.
        neg, pos = endpoint(A, -1), endpoint(A, 1)
        scale = max(1, neg.__ceil__())
        L = (neg + pos) / scale
        di = [sum(x * x + y * y for x, y in row) for row in A]
        D = Q(sum(di), scale**2)
        sums = sums_by_type(A)
        for k in range(2, n + 1):
            for tau in parts(k):
                if 1 in tau:
                    continue
                v, imag = sums.get(tau, (0, 0))
                c = len(tau)
                check(
                    imag == 0
                    and Q(abs(v) * centralizer(tau), scale**k)
                    <= D**c * L ** (k - 2 * c),
                    "spectral-diameter cycle bound",
                )
                cases += 1
        if n in (5, 6):
            lam = (3, n - 3)
            f = skew(lam, ())
            poly = [ONE, ZERO]
            for k in range(2, n + 1):
                poly.append(
                    sum(
                        (
                            D * D * L ** (2 * j - 4) * poly[k - j]
                            for j in range(2, k + 1)
                        ),
                        ZERO,
                    )
                    / k
                )
                mass = absolute = ZERO
                for tau in parts(k):
                    if 1 in tau:
                        continue
                    ratio = Q(character(lam, tau + (1,) * (n - k)), f)
                    mass += ratio**2 / centralizer(tau)
                    absolute += abs(ratio * Q(sums.get(tau, (0, 0))[0], scale**k))
                check(absolute**2 <= mass * poly[k], "whole support coefficient bound")
        A2 = mm(A, A)
        A3 = mm(A2, A)
        A5 = mm(A3, A2)
        last = sum(
            (x * x + y * y) * gm((x, y), A2[j][i])[0]
            for i, row in enumerate(A)
            for j, (x, y) in enumerate(row)
        )
        s5 = sum(A5[i][i][0] - 5 * di[i] * A3[i][i][0] for i in range(n)) + 5 * last
        check(s5 == 5 * sums.get((5,), (0, 0))[0], "five-cycle inclusion-exclusion")
        norm = max(neg, pos)
        check(
            abs(s5) <= sum(di) * norm**3 + 5 * norm * sum(t * t for t in di),
            "five-cycle row bound",
        )
        if n <= 6:
            for tau in ((3,), (4,), (3, 2), (3, 3)):
                if sum(tau) > n:
                    continue
                perm = []
                for j in tau:
                    i = len(perm)
                    perm.extend(list(range(i + 1, i + j)) + [i])
                trace = (0, 0)
                for ids in permutations(range(n), sum(tau)):
                    term = (1, 0)
                    for i, sigma_i in enumerate(perm):
                        term = gm(term, A[ids[i]][ids[sigma_i]])
                    trace = (trace[0] + term[0], trace[1] + term[1])
                expected = sums.get(tau, (0, 0))
                check(
                    trace
                    == (centralizer(tau) * expected[0], centralizer(tau) * expected[1]),
                    "distinct-tensor trace",
                )
    # Independent integer evaluation of the Walsh six-cycle, grouping the last column.
    m = 16
    A = [[(-1) ** (bin(i & j).count("1")) for j in range(m)] for i in range(m)]
    check(
        all(
            sum(x * y for x, y in zip(A[i], A[j])) == m * (i == j)
            for i in range(m)
            for j in range(m)
        ),
        "Walsh orthogonality",
    )
    total = 0
    for a, b, c in permutations(range(m), 3):
        x = [i * j for i, j in zip(A[a], A[b])]
        y = [i * j for i, j in zip(A[b], A[c])]
        z = [i * j for i, j in zip(A[c], A[a])]
        sz = sum(z)
        total += sum(
            x[i] * y[j] * (sz - z[i] - z[j])
            for i in range(m)
            for j in range(m)
            if i != j
        )
    check(Q(2 * total, 4**6) == Q(105, 2) and Q(105, 2) > 32, "Walsh obstruction")
    return cases


def wick(lam, tau):
    from itertools import product

    k = sum(tau)
    pi = []
    for j in tau:
        off = len(pi)
        pi.extend(list(range(off + 1, off + j)) + [off])
    count = 0
    for sig in permutations(range(k)):
        inv = [sig.index(i) for i in range(k)]
        c = cycles(sig)
        r = cycles(tuple(pi[inv[i]] for i in range(k)))
        ids = {i: a for a, cy in enumerate(r) for i in cy}
        for rows in product(range(len(lam)), repeat=len(r)):
            nchoices = 1
            for cy in c:
                nchoices *= min(lam[rows[ids[i]]] for i in cy)
            count += nchoices
    return count


def gaussian_tests():
    count = 0
    for lam in ((3, 2), (3, 3, 3), (6, 3, 3), (5, 4, 4, 4)):
        n = sum(lam)
        cols = [sum(v >= j for v in lam) for j in range(1, lam[0] + 1)]
        v2 = sum(x * x for x in lam + tuple(cols))
        v3 = sum(x**3 for x in lam + tuple(cols)) + n
        v3 += 3 * sum(lam[i] * cols[j] for i in range(len(lam)) for j in range(lam[i]))
        check(
            wick(lam, (2,)) == v2
            and wick(lam, (3,)) == v3
            and 7 * v3 <= 81 * n * n + 7 * n,
            "Ferrers Wick moments",
        )
        q = root(n)
        a = root(Q(13, 5) * q**3, 4) + 2
        g = Q(291, 100) * root(q) + 2 * root(2 * (1 + hi(q))) + 2
        a6 = root(Q(81, 7) * q**4 + q * q, 6) + 2
        t = 1 + root(5 * Q(367880, 10**6)) * exp_upper((1 + hi(5)) / 10)

        def V(j):
            top = (
                a**4
                if j == 2
                else min(a**4 * g ** (2 * j - 4), a6**6 * g ** (2 * j - 6))
            )
            linear = min(a * a * g, a6**3) * g ** (2 * j - 4)
            return (
                top
                + 2 * j * linear * t
                + (g + t) ** (2 * j)
                - g ** (2 * j)
                - 2 * j * g ** (2 * j - 1) * t
            )

        for tau in ((2, 2), (3,), (4,), (3, 2), (5,)):
            exact = wick(lam, tau)
            m = ONE
            for j in tau:
                m *= V(j)
            ch = abs(character(lam, tau + (1,) * (n - sum(tau))))
            check(
                exact <= m
                and ch * factorial(n)
                <= exact * factorial(n - sum(tau)) * skew(lam, ()),
                "mixed Ferrers trace and character",
            )
            count += 1
    return count


def exp_pair(x):
    if x < 0:
        lower, upper = exp_pair(-x)
        return 1 / upper, 1 / lower
    m = max(1, x.__ceil__())
    y = x / m
    s = t = ONE
    for j in range(1, 24):
        t *= y / j
        s += t
    return s**m, (s + t * y / (24 * (1 - y / 25))) ** m


def sphere_tests():
    # Exact sphere moments with a Taylor majorant, including s*K/d>1.
    count = 0
    for eig in ((-1, 0, 2), (-1, -1, -1, 3), (Q(-1, 2), 0, 1, 2), (-1, 0, 0, 0, 4)):
        vals = list(map(Q, eig))
        d = len(vals)
        K = max(vals)
        for s in (ONE, Q(3), Q(5)):
            rho = s / d
            alpha = min(rho, Q(3, 5) / K)
            b = 1 / alpha - 1 / rho
            upper = exp_pair(s * b)[0]
            for x in vals:
                upper /= 1 - rho * (x - b)
            order = 90
            hs = [ONE] + [ZERO] * order
            for x in vals:
                for m in range(1, order + 1):
                    hs[m] += x * hs[m - 1]
            M = ZERO
            t = ONE
            for m, coef in enumerate(hs):
                M += coef * t
                t *= s / (d + m)
            v = s * max(map(abs, vals))
            err = v ** (order + 1) / factorial(order + 1) / (1 - v / (order + 2))
            check(M + err <= upper, "compact-sphere determinant majorant")
            count += 1
    # Direct immanant on nontrivial cores; equicorrelation includes a Gaussian-pole case.
    for lam, entry in (((3, 3, 3), Q(1, 2)), ((3, 3), Q(3, 4)), ((3, 2), Q(-1, 5))):
        n = sum(lam)
        K = max(abs((n - 1) * entry), abs(entry))
        D = n * (n - 1) * entry**2
        f = skew(lam, ())
        imm = sum(
            (
                Q(factorial(n) * character(lam, tau), f * centralizer(tau))
                * entry ** sum(j for j in tau if j > 1)
                for tau in parts(n)
            ),
            ZERO,
        )
        base = sum(hi(x) for row in range(len(lam)) for x in range(1, lam[row] + 1))
        base -= sum(r * lo(r) for r in lam)
        base += sum(hi(n + j - i) for i, r in enumerate(lam) for j in range(r))
        base -= lo(factorial(n))
        S = ZERO
        h = len(lam)
        cap = base
        for i in reversed(range(h)):
            s = lam[i] - S
            d = n - i
            rho = s / d
            alpha = min(rho, Q(3, 5) / K)
            ratio = rho / alpha
            cap += d * (ratio - 1 - lo(ratio)) + alpha * alpha * series(alpha * K) * D
            S += alpha
        check(imm >= 0 and (imm == 0 or hi(imm) <= cap), "finite complete flag cap")
        count += 1
    return count


def determinant(a):
    if not a:
        return ONE
    out = ZERO
    for p in permutations(range(len(a))):
        term = (-1) ** sum(
            p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p))
        )
        for i, j in enumerate(p):
            term *= a[i][j]
        out += term
    return out


def determinant_tests():
    count = 0
    for lam in ((3, 2), (3, 3, 3), (6, 3, 3), (7, 4, 4, 4)):
        h = len(lam)
        n = sum(lam)
        a = [v + h - i - 1 for i, v in enumerate(lam)]
        for k in range(1, min(n, 7) + 1):
            for mu in parts(k):
                if len(mu) > h:
                    continue
                b = [(mu[j] if j < len(mu) else 0) + h - j - 1 for j in range(h)]
                mat = [
                    [Q(1, factorial(x - y)) if x >= y else ZERO for y in b] for x in a
                ]
                check(
                    skew(lam, mu) == factorial(n - k) * determinant(mat),
                    "skew determinant minor",
                )
                count += 1
    return count


def check_budget(q):
    K = Q(22)
    delta = Q(3, 25)
    c = Q(159, 125)
    tau = Q(1919, 10000)
    check(
        K * tau * tau + tau > 1 and exp_upper(4 * delta) < 2 * (1 - tau),
        "hereditary deletion",
    )
    check(
        exp_upper(2 * delta) < c and c * (hi(q * q) + Q(3271, 1000)) < K and 14 * c < K,
        "baseline scale envelope",
    )
    check(
        ONE / exp_pair(ONE)[0] < Q(367880, 1000000) and exp_upper(ONE) < 3,
        "exponential brackets",
    )
    check(series(Q(99, 100)) < 4 and exp_pair(Q(4))[0] > 16, "elementary constants")


def certify_height_intervals(q, K, beta, J, edges):
    check(
        edges[0] == 50
        and edges[-1] == 100
        and all(a < b for a, b in zip(edges, edges[1:])),
        "core height interval cover",
    )
    results = []
    for a, b in zip(edges, edges[1:]):
        ok, checks = certify(q, K, beta, J, (Q(a, 100), Q(b, 100)))
        check(ok, f"threshold {q * q}, height endpoints {a}, {b}: {checks}")
        results.append(checks)
    return results


def main():
    q0 = 500
    J0 = 680
    check_budget(q0)
    print(
        "Exact tests: {} cycle classes and one Walsh six-cycle, {} restriction levels,"
        " {} skew minors, {} Wick comparisons, {} sphere/flag cases.".format(
            matrix_tests(),
            char_tests(),
            determinant_tests(),
            gaussian_tests(),
            sphere_tests(),
        )
    )
    details = certify_height_intervals(
        q0, Q(22), Q(3, 550), J0, (50, 70, 80, 86, 90, 94, 97, 99, 100)
    )
    print(f"Unconditional baseline: all n >= {q0 * q0:,}; Q={q0}; fixed J={J0}.")
    print(
        f"Largest endpoint small-support slope <= {max(d[0] for d in details)};"
        f" beta0=3/550; largest D0 <= {max(d[2] for d in details)}."
    )
    print(
        f"Certified {len(details)} height intervals, "
        f"{sum(details[0][3].values())} support intervals per height interval."
    )
    print("Supplied scaling pair | sufficient order | fixed cutoff")
    for k, rows in (
        (25, [(400, 200), (400, 200), (395, 175)]),
        (8, [(145, 50), (150, 58), (140, 45)]),
        (6, [(120, 40), (120, 40), (115, 36)]),
        (4, [(90, 30), (94, 32), (88, 28)]),
    ):
        for (q, J), (label, beta) in zip(
            rows,
            (("log(K)/(2K)", lo(k) / (2 * k)), ("1/10", Q(1, 10)), ("1/4", Q(1, 4))),
        ):
            ok, details = certify(q, Q(k), beta, J)
            check(ok, f"fixed pair {k}, {label}: {details}")
            print(f"K={k}, beta={label} | {q * q:,} | {J}")
    for k, beta, q, J, edges in (
        (Q(8), Q(1, 80), 240, 180, (50, 80, 90, 97, 100)),
        (Q(15, 2), Q(9, 1000), 350, 250, (50, 100)),
    ):
        certify_height_intervals(q, k, beta, J, edges)
        print(f"K={k}, beta={beta} (constant-scaling input) | {q * q:,} | {J}")
    print("All rational inequalities passed.")


if __name__ == "__main__":
    main()
