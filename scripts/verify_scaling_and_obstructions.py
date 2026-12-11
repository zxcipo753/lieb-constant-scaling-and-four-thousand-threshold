"""Exact scalar certificates and small complex-Gram stress tests. Python 3.8+."""
from fractions import Fraction as Q
from math import ceil, comb, factorial, floor, isqrt, prod
from functools import lru_cache
from random import Random


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


@lru_cache(maxsize=1024)
def log_interval(x):
    x = Q(x)
    check(x > 0, "log domain")
    if x < 1:
        a, b = log_interval(1 / x)
        return -b, -a
    k = x.numerator.bit_length() - x.denominator.bit_length()
    if x < 2**k:
        k -= 1
    unit = 2**72
    m = x / 2**k

    def series(q):
        z = (q - 1) / (q + 1)
        s = sum(2 * z**j / j for j in range(1, 50, 2))
        return s, s + 2 * z**51 / (51 * (1 - z*z))

    l2, u2 = series(Q(2))
    return (k*l2 + series(Q(floor(m*unit), unit))[0],
            k*u2 + series(Q(ceil(m*unit), unit))[1])


def bulk_interval(L, end, panels):
    """Directed rectangles for t(1-3t)/[(1-t)(1-t+3Lt^2)]."""
    width = end / panels
    scale = 10**15
    lower = upper = 0
    for i in range(panels):
        a, b = i*width, (i+1)*width
        lower += floor(scale*a*(1-3*b) / ((1-a)*(1-a+3*L*b*b)))
        upper += ceil(scale*b*(1-3*a) / ((1-b)*(1-b+3*L*a*a)))
    return width*lower/scale, width*upper/scale


PAIRS = [(Q(8), Q(9, 40), Q(1, 80)), (Q(15, 2), Q(1, 6), Q(9, 1000))]


def constants():
    for K, s, beta in PAIRS:
        lo, _ = log_interval(1/s)
        check(K*s*lo**2 >= 4 and K*s*(1-s) >= 1, "path constants")
        check(bulk_interval(K-1, s, 2048)[0] > beta, "scaled bulk")
    check(25*bulk_interval(Q(25), Q(1, 3), 16384)[0] > Q(11,50),
          "standalone bulk at 25")
    check(all(5*(1-3*t)>=3*(1-t) for t in (Q(0),Q(1,6))), "affine bulk bound")
    n = 10**60
    err = Q(2,1000) + 64*(Q(2,10**6) + Q(4,10**12))
    check(err + (1+3*log_interval(n+3)[1])/n < Q(5,2)-log_interval(12)[1],
          "rank-three counterexample to K=4")


# Exact arithmetic in Z[w], w^2 = c*w-1. c=0 gives i, c=-1 gives a cube root.
def mul(z, w, c=0):
    a, b = z
    x, y = w
    return a*x-b*y, a*y+b*x+c*b*y


def conj(z, c=0):
    return z[0]+c*z[1], -z[1]


def norm(z, c=0):
    a, b = z
    return a*a+c*a*b+b*b


def dot(v, w, c=0):
    terms = [mul(conj(x,c), y,c) for x,y in zip(v,w)]
    return sum(x for x,y in terms), sum(y for x,y in terms)


def gram(cols, c=0):
    return [[dot(v,w,c) for w in cols] for v in cols]


def ryser(G, c):
    n = len(G)
    check(1 <= n <= 14, "Ryser size")
    rows = [(0,0)]*n
    last = real = imag = 0
    for k in range(1, 2**n):
        mask = k ^ (k >> 1)
        bit = mask ^ last
        j = bit.bit_length()-1
        sign = 1 if mask & bit else -1
        p = (1,0)
        for i, (a,b) in enumerate(rows):
            x,y = G[i][j]
            rows[i] = a+sign*x, b+sign*y
            p = mul(p, rows[i], c)
        # Consecutive Gray masks have alternating cardinality parity.
        sign = 1 if (n-k) % 2 == 0 else -1
        real += sign*p[0]
        imag += sign*p[1]
        last = mask
    check(imag == 0 and real > 0, "real positive permanent")
    return real


def damped(G, c, t):
    # Clear each normalized column separately. Square roots cancel in permanents.
    n = len(G)
    H = []
    for i in range(n):
        row = []
        for j in range(n):
            a,b = G[i][j]
            m = t[j].denominator if i == j else t[j].numerator
            row.append((m*a, m*b))
        H.append(row)
    return Q(ryser(H,c), prod(t[j].denominator*G[j][j][0] for j in range(n)))


def check_fisher(G,c):
    n = len(G)
    t = Q(1,4)
    p = damped(G,c,[t]*n)
    M = [[(-x,-y) for x,y in row] for row in G]
    for i in range(n):
        minor = [row[:i]+row[i+1:] for row in G[:i]+G[i+1:]]
        r = damped(minor,c,[t]*(n-1))/p
        M[i][i] = (G[i][i][0]*(1/(t*(1-t)*r*r)-1),0)
    # Exact Hermitian Schur complements test diag(norms/[t(1-t)r_i^2])-G.
    for j in range(n):
        pivot, im = M[j][j]
        check(im==0 and pivot>=0, "Fisher pivot")
        if pivot == 0:
            check(all(M[k][j]==(0,0) for k in range(j+1,n)), "zero Fisher pivot")
            continue
        for k in range(j+1,n):
            for l in range(j+1,n):
                x,y = mul(M[k][j],M[j][l],c)
                a,b = M[k][l]
                M[k][l] = a-Q(x,pivot), b-Q(y,pivot)


def water(p, K):
    if sum(p) <= K:
        return 0
    ordered = sorted(p, reverse=True) + [0]
    tail = sum(p)
    for m, a in enumerate(ordered[:-1], 1):
        tail -= a
        if tail < K:
            h = m/(K-tail)
            if h*a >= 1 and h*ordered[m] <= 1:
                return h
    raise RuntimeError("water filling")


def dual2(cols, K):
    """Float only locates a direction. Rational primal and dual certify it."""
    n = len(cols)
    norms = [dot(v,v)[0] for v in cols]
    ones = [Q(1)]*n

    def feasible(y, cap):
        a = b = x = z = Q(0)
        for (v,w), h, s in zip(cols,y,norms):
            f = h/s
            a += f*norm(v)
            b += f*norm(w)
            re,im = mul(v,conj(w))
            x += f*re
            z += f*im
        return a <= cap and b <= cap and (cap-a)*(cap-b) >= x*x+z*z

    if feasible(ones,K):
        return ones, ones
    vec = [(complex(*v),complex(*w)) for v,w in cols]
    u,v = 1+0j, 0j
    for _ in range(300):
        inner = [a.conjugate()*u+b.conjugate()*v for a,b in vec]
        p = [abs(x)**2/s for x,s in zip(inner,norms)]
        h = water(p,float(K))
        w = [x/(s*max(1,h*q)) for x,s,q in zip(inner,norms,p)]
        u,v = (sum(ab[j]*x for ab,x in zip(vec,w)) for j in (0,1))
        length = (abs(u)**2+abs(v)**2)**0.5
        u,v = u/length,v/length
    direction = [(round(x.real*2**52),round(x.imag*2**52)) for x in (u,v)]
    size = dot(direction,direction)[0]
    p = [Q(norm(dot(direction,v)),size*s) for v,s in zip(cols,norms)]
    h = water(p,K)
    check(h > 0, "nonzero dual multiplier")
    y = [1/max(Q(1),h*q) for q in p]
    check(sum(min(1,h*q) for q in p) == K*h, "dual value")
    if feasible(y,K):
        return y, y
    eps = Q(1,10**24)
    check(feasible(y,K+eps), "rational spectral certificate")
    primal = [q*K/(K+eps) for q in y]
    radius = Q(2,10**12)
    check(2*n*eps/K <= radius**2, "optimizer enclosure")
    return primal, [min(Q(1),q+radius) for q in primal]


def stress(name, G, scale, c=0, reference=None, spectrum=()):
    n = len(G)
    ones = [Q(1)]*n
    p = damped(G,c,ones)
    if reference is not None:
        check(p == reference, name+" permanent")
    diagonal = [G[i][i][0] for i in range(n)]
    W = [[Q(norm(G[i][j],c),diagonal[i]*diagonal[j]) if i != j else Q(0)
          for j in range(n)] for i in range(n)]
    energy = sum(map(sum,W))
    L = max(map(sum,W))
    lp = log_interval(p)[0]
    check(lp >= energy*bulk_interval(L,Q(1,3),96)[1], name+" bulk")
    if n<=10:
        check_fisher(G,c)
    degrees = list(map(sum,W))
    cuts = [(q,sum(max(0,v-q) for v in degrees)) for q in set(degrees)]
    width = Q(1,192)
    majorant = 0
    for j in range(64):
        a,b = j*width,(j+1)*width
        majorant += ceil(10**12*max(b*max(0,(1-3*a)*energy/(1-a)-3*excess)/
                         (1-b+3*q*a*a) for q,excess in cuts))
    check(lp >= width*majorant/10**12, name+" degree profile")
    # Closed spectral lower bound on rational spectra, with directed roots/logs.
    sf = Q(0)
    for tau in map(Q,spectrum):
        if tau > 4:
            d2 = 1-4/tau
            den = 10**22
            d = Q(isqrt(floor(d2*den**2)),den)
            up = d+Q(1,den)
            check(d*d <= d2 <= up*up, name+" spectral root enclosure")
            sf += tau*(log_interval((1+up)/(1-up))[1]-2*d)
    check(lp >= sf, name+" spectrum")
    for K,s,beta in PAIRS:
        primal, upper = scale(K)
        cost = 1/prod(primal)
        f2 = sum(W[i][j]*upper[i]*upper[j] for i in range(n) for j in range(n))
        check(log_interval(p/cost)[0] >= beta*f2, name+" scaled bulk")
        check(p >= cost*damped(G,c,[s*q for q in upper]), name+" full path")


def downstream():
    """Substitute into the baseline Schur, Wishart and character inequalities."""
    root, K, beta, D = 1600, Q(8), Q(1,80), 710000
    N, J = root**2, 153600
    d = N*Q(9695,10000)
    e = Q(27183,10000)
    lo = lambda x: log_interval(x)[0]
    hi = lambda x: log_interval(x)[1]
    def sqrt_up(x):
        m = 10**9
        return Q(isqrt(floor(x*m*m))+1,m)
    check(lo(e)>1 and d*d <= N*(N-J) and J*50 == 3*N, "chord and e")
    check(lo(root)/2>3 and Q(root,root-1)<Q(root,1000), "Schur baseline domain")
    check(hi(N)/4+Q(1501,1000)<Q(26,5) and Q(9,2)<Q(26,5), "baseline")
    q = Q(4)*K/(root-1)
    slope = Q(108,100)/(root*(1-Q(1,root))**2*(1-q))
    check(q<1 and (beta-slope)*D>Q(26,5)*root, "Schur energy cap")
    check(5*322**4>=13*root**3 and
          Q(291,100)*40+2*sqrt_up(2*(1+hi(root)))<=125, "Gaussian means")

    def wishart(v):
        return Q(1,2)+4*sum(v**k/(k+2) for k in range(1,43))+4*v**43/(45*(1-v))
    def shell(s, first=False):
        m = isqrt(s-1)+1
        p, y = Q((322+m)**4,d*d), 2*K*(125+m)**2/d
        if first:
            check(y<1 and p*wishart(y)<beta/2, "first shell")
            return
        candidates = []
        for cap in map(Q, ("0.60","0.65","0.70","0.78","0.85","0.90")):
            r = min(Q(1),cap/y)
            v = r*r*p*wishart(r*y)
            if v <= 100*beta:
                candidates.append(J*hi(1/r)+max(0,v-beta)*D)
        check(bool(candidates), "shell radius")
        return min(candidates)
    shell(100,True)
    a, count = 100, 0
    while a < 4000000:
        b = min(4000000, a+max(1,a//25))
        check(shell(b)<a-50, "Wishart shell "+str(a))
        a, count = b, count+1
    check(shell(2*a)<a-100 and a>J*hi(2)+100, "dyadic shells")
    check(hi(1600*(count+2))<50, "total exceptional contribution")

    edges = [300,315,350,390,440,500,580,680,800,950,1150,1400,1750,5000]
    bands = [(300,300)]+list(zip(edges,edges[1:]))
    check(lo(Q(201,200))**2*J>Q(9,4) and (2*e)**20 < 128**7, "character constants")
    min_margin = None
    for left,right in bands:
        k, b = Q(left*N,5000), Q(right,5000)
        if left == 1750:
            B = e*128/k
        else:
            v = sqrt_up(b)
            C = sqrt_up(1/(1-b))*min(Q(25,4),Q(201,200)*max(1+10*v,e*(1+5*v)/2))
            B = e*C*C/k
        margins = []
        for j in [101,102,103,105,107,110,115,125,145]:
            rho = Q(j,100)
            x = B*rho*rho
            z = 4*K*K*x
            if z < 1:
                h = Q(1,2)+16*z/(3*(1-z))
                pref = 8*len(bands)*rho/(rho-1)*(1+h)*x*(D+1/beta)
                margins.append(k*lo(rho)-max(0,h*(x*D)**2/2-beta*D)-hi(pref))
        check(bool(margins) and max(margins)>0, "character band "+str(left))
        m = max(margins)
        min_margin = m if min_margin is None else min(m,min_margin)
    print("Downstream: N=%d, %d finite shells, %d bands, margin > %d."
          % (N,count,len(bands),floor(min_margin)))


def main():
    constants()
    for sizes in ([14],[10,3,1],[8,6],[1]*14):
        blocks = [i for i,m in enumerate(sizes) for _ in range(m)]
        G = [[(int(i==j),0) for j in blocks] for i in blocks]
        def scale(K):
            y = [min(Q(1),K/sizes[i]) for i in blocks]
            return y,y
        stress("cliques",G,scale,reference=prod(map(factorial,sizes)),spectrum=sizes)
    n = 12
    for rho in (Q(-1,n-1),Q(-1,17),Q(1,8),Q(2,3),Q(10,11),Q(1)):
        a,b = rho.as_integer_ratio()
        G = [[(b if i==j else a,0) for j in range(n)] for i in range(n)]
        spec = [1+(n-1)*rho]+[1-rho]*(n-1)
        def scale(K):
            y = [min(Q(1),K/max(spec))]*n
            return y,y
        ref = sum(comb(n,j)*factorial(j)*rho**j*(1-rho)**(n-j) for j in range(n+1))
        stress("equicorrelation",G,scale,reference=ref,spectrum=spec)
    roots = [(1,0),(0,1),(-1,0),(0,-1)]
    zero = (0,0)
    fourier = [tuple(roots[(k*j)%4] for k in (0,1,2)) for j in range(4)]*3
    hesse = []
    for w in [(1,0),(0,1),(-1,-1)]:
        triple = [zero,(1,0),(-w[0],-w[1])]
        hesse.extend(tuple(triple[k:]+triple[:k]) for k in range(3))
    for name,cols,c in [("partial DFT",fourier,0),("Hesse SIC ETF",hesse,-1)]:
        G = gram(cols,c)
        r = len(cols[0])
        tau = Q(len(cols),r)
        if c == -1:
            check(all(norm(G[i][j],c)==1 for i in range(9) for j in range(i)),
                  "SIC equiangularity")
        for i in range(r):
            for j in range(r):
                value = dot([v[i] for v in cols],[v[j] for v in cols],c)
                check(value == (tau*G[0][0][0]*(i==j),0),"tight frame")
        def scale(K):
            y = [min(Q(1),K/tau)]*len(G)
            return y,y
        stress(name,G,scale,c,spectrum=[tau]*r)
    rng = Random(39017)
    # Rounded complex Gaussian columns. Every test uses the exact rounded data.
    for n,r,skew in [(7,7,1),(8,4,1),(10,2,1),(13,2,4),(14,2,3),(12,2,8)]:
        cols = [[(round(1000*rng.gauss(0,1)*(skew if j==0 else 1)),
                  round(1000*rng.gauss(0,1)*(skew if j==0 else 1)))
                 for j in range(r)] for _ in range(n)]
        def scale(K):
            if r == 2:
                return dual2(cols,K)
            if n <= K:
                return [Q(1)]*n,[Q(1)]*n
            # A frame's norm is bounded by its Frobenius norm.
            G = gram(cols)
            tr2 = sum(Q(norm(G[i][j]),G[i][i][0]*G[j][j][0])
                      for i in range(n) for j in range(n))
            check(tr2 <= K*K, "unscaled Wishart certificate")
            return [Q(1)]*n,[Q(1)]*n
        stress("Wishart",gram(cols),scale)
    cols = [((1,0),zero)]*8 + [((1,0),w) for w in roots] + [(zero,(1,0))]*2
    def scale(K):
        y,u = dual2(cols,K)
        check(min(y)<1 and max(y)==1 and y==u, "mixed active and inactive")
        return y,u
    stress("spike and bulk",gram(cols),scale)
    cols, projections = [], []
    for j,(a,b) in enumerate([(3,1)]*5+[(1,3),(1,8)],1):
        for sign in (1,-1):
            v = [zero]*8
            v[0], v[j] = (a,0), (0,sign*b)
            cols.append(v)
            projections.append(Q(a*a,a*a+b*b))
    def scale(K):
        h = water(projections,K)
        y = [1/max(Q(1),h*p) for p in projections]
        check(sum(a*b for a,b in zip(projections,y))==K, "saturated common axis")
        check(all(y[j]==y[j+1] and 2*y[j]*(1-projections[j])<=K
                  for j in range(0,14,2)), "private axes")
        return y,y
    stress("multiscale paired spikes",gram(cols),scale,
           spectrum=[sum(projections)]+[2*(1-p) for p in projections[::2]])
    for trial in range(12):
        n = 5+trial%3
        cols = [[(rng.randrange(-5,6),rng.randrange(-5,6)) for _ in range(3)]
                for _ in range(n)]
        stress("random integer Gram",gram(cols),lambda K: ([Q(1)]*n,[Q(1)]*n))
    print("PASS: scalar enclosures, rank-three obstruction, 32 exact Gram cases, 64 scalings.")
    downstream()


if __name__ == "__main__":
    main()
