#!/usr/bin/env python3
"""Standalone rational certificate for the ordinary immanant inequality."""
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, factorial, isqrt
from itertools import permutations
from collections import Counter
import ast
from pathlib import Path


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
    """Upper decimal grid bound, checked entirely with integers."""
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


@lru_cache(maxsize=6000)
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


@lru_cache(maxsize=500)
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


def root_down(x):
    return max(ZERO, root(x) - Q(1, SCALE))


K = Q(39, 5)
BETA = Q(31, 1000)
DAMP = Q(61, 100)
THETA = Q(4, 5)
STRETCH = Q(601, 500)


def scaling_certificate():
    """Check the hereditary induction and the separate costs of every row."""
    L = K - 1
    a=1-DAMP
    price=exp_upper(2*BETA*L)
    for i in range(256):
        left=1+(price-1)*i/256
        mu=(1+(price-1)*(i+1)/256)*price
        middle=mu+2*DAMP-2*DAMP*(mu-a+DAMP)/(mu+4*DAMP)
        check(middle>0 and mu*middle>DAMP*(mu-a), "gamma compression")
        reciprocal=1/(mu-DAMP*(mu-a)/middle)
        check(left+DAMP**2*a*L*reciprocal/price >= price,
              "private variance induction")
    # b near zero uses p=DAMP and z1=z0-v*b.
    z0 = root_down(1/DAMP - 1)
    zhi = root(1/DAMP - 1)
    velocity = Q(3)
    cut = Q(1, 20)
    zmin = z0 - velocity*cut
    check(zmin > 0 and
          velocity*2*zmin/(1+zhi*zhi) >= THETA+velocity**2/(THETA*K),
          "inactive tangent at zero")
    # A small fixed menu of initial / terminal public amplitudes.
    zgrid = [Q(i, 16) for i in range(54)]
    candidates = []
    for z in zgrid:
        p = 1/(1+z*z)
        if p <= DAMP:
            for z1 in zgrid:
                if z1 > z:
                    break
                candidates.append((p,z,z1,lo((1+z*z)/(1+z1*z1))))
    # Include the exact top damping even when its square root is off the grid.
    for z1 in zgrid:
        if z1 <= z0:
            candidates.append((DAMP,zhi,z1,lo(1/(DAMP*(1+z1*z1)))))
    # Cache successful witnesses for adjacent boxes without weakening any test.
    for active in (False, True):
        last = None
        panels = 2000
        start = 0 if active else (cut*panels).__floor__()
        for i in range(start,panels):
            left,right = Q(i,panels),Q(i+1,panels)
            if active:
                dlo = root_down(left)
                row = K*right-right*right
                bb = ONE
            else:
                row = L
                bb = right

            def works(choice):
                p,z,z1,credit = choice
                if active:
                    dz = root(1/p-left)-dlo*z1
                    price = dz**2/(THETA*K)
                else:
                    price = (z-z1)**2/(THETA*K*left)
                return credit >= THETA*bb + price + 2*BETA*row*(1-p/DAMP)

            if last is not None and works(last):
                continue
            # The midpoint of a small list is often a better warm start.
            best = None
            best_margin = None
            for choice in candidates:
                p,z,z1,credit = choice
                if active:
                    price = (root(1/p-left)-dlo*z1)**2/(THETA*K)
                else:
                    price = (z-z1)**2/(THETA*K*left)
                margin = credit-THETA*bb-price-2*BETA*row*(1-p/DAMP)
                if best_margin is None or margin > best_margin:
                    best,best_margin = choice,margin
            check(best_margin is not None and best_margin >= 0,
                  ("diagonal scaling",active,left,right,best_margin))
            last = best


@lru_cache(maxsize=1)
def finite_width_envelope():
    return width_finite()


def width_cap(l, qtop, b=ONE):
    if qtop is None:
        return Q(33,10)
    global_width = min(Q(16,5)*(1-1/qtop), finite_width_envelope()[min(100,(b*qtop).__floor__())])
    area_width = STRETCH/(1+STRETCH)*(2+qtop*(1/l-l))
    # At width two the convex padding formula already applies.
    return max(Q(2), min(global_width,area_width))


@lru_cache(maxsize=160)
def geometry(l,b,C):
    """R, S, T and G bound row squares, trace moments and the squared norm."""
    row = min((C+1)*b-C*l**3, (C+1)*Q(2,3)*root((C+1)/(3*C)))
    a = C-1
    extra = 1-l*l
    second = min(row+b, 2*b**3+(2+a)*b*extra+extra**2/(a*l))
    third = min((C+3)*b*row+b*b,
                b**4+(C*C+C+1)*b*b*extra+b*b+3*min(ONE,b*row))
    edge = b*(1+root(C))**2
    return row,second,third,edge


def ferrers_edge(q,l,b,C,edge):
    # h+floor(t*h) columns, at most excess/(floor(t*h)+1) remaining rows.
    # An additional column bounds the width rounding in the right block.
    for k in range(1,46):
        t = Q(k,20)
        if t >= C-1:
            continue
        hh = min(b,(1-l*l)/(t*l))
        rhs = (root(hh)+root((C-1-t)*b+1/q))**2
        edge = min(edge,b*(1+root(1+t))**2+rhs)
    return up(edge)


def flag_cap(q,l,b,C):
    row = geometry(l,b,C)[0]
    z = C*b*K/(q-b)
    check(z < 1, "orbital pole")
    a=C-1
    content=(C+1)*b*(1-l*l)-(1-b*b)**2/(a*b)
    intercept=b*(Q(15,16)+(hi(q)-lo(l))/2)+content/2-(lo(q)+lo(2)/2)/q
    check(q>=64 and l>=Q(1,2) and intercept>0, "large energy crossover")
    bounds=[]
    for v in (ONE,Q(49,50),Q(24,25),Q(47,50),Q(23,25),Q(9,10),Q(7,8)):
        full=series(v*z)
        base=series(v*b*K/(q-b))
        weighted=(b**3-l*(1-b*b)/a)*base+C*C*b*(1-l*l)*full/a
        m=v*v*min(row*full,weighted)/(q*(1-b/q)**2)
        if m<BETA:
            bounds.append(BETA*(intercept/q-lo(v)+v-1)/(BETA-m))
    check(bool(bounds),"flag slope")
    return up(min(bounds))


UNIT = 10**18


def fixed_up(x):
    return (x*UNIT).__ceil__()


def mul_up(x,y):
    return (x*y+UNIT-1)//UNIT


@lru_cache(maxsize=3000)
def rectangle_trace_root(h,w,k):
    """Upper 1/k power of a single trace, by the hook-character identity."""
    value=factorial(k)*sum((-1)**i*comb(k-1,i)*comb(h+k-i-1,k)*comb(w+k-i-1,k)
                           for i in range(min(h,w,k)))
    check(value>0,"rectangular trace moment")
    denom=1000
    power=value*denom**k
    high=1<<((power.bit_length()+k-1)//k)
    low=0
    while high-low>1:
        m=(high+low)//2
        if m**k>=power:
            high=m
        else:
            low=m
    return Q(high,denom)


def rectangle_blocks(q,l,b,C):
    h=(b*q).__ceil__()
    blocks=[((h,(C*b*q).__ceil__()),)]
    for t in (HALF,ONE,Q(3,2),Q(2)):
        if t<C-1:
            height=(q*min(b,(1-l*l)/(t*l))).__ceil__()
            if height:
                blocks.append(((h,((1+t)*b*q).__ceil__()),
                               (height,((C-1-t)*b*q+1).__ceil__())))
    return blocks


def small_support(q,J,l,b,C):
    row,ms,mt,edge = geometry(l,b,C)
    edge = ferrers_edge(q,l,b,C,edge)*q
    m2 = ms*q**3
    m3 = mt*q**4+q*q
    m4 = (b**5+(1-l*l)*b**3*(C**3+C*C+C+1)+b**3+6*ms)*q**5+5*ms*q**3
    totals = [0]*(J//2+1)
    totals[1] = fixed_up(min(row-l**3,(C+1)*b*(1-l*l))*q/(2*(q*q-1)*BETA))
    blocks=rectangle_blocks(q,l,b,C)
    start = 3
    # Bound mixed moments at the endpoint of each support group, then
    # extract only the coefficients of supports belonging to that group.
    for end in sorted(set(list(range(6,J,4))+[J])):
        d = q*q*root_down(1-(end-1)/(q*q))
        r = 2*end-4
        fourth = min((root(m2)+end-2)**2, m2+r*edge+Q(r*r,8))
        sixth = (root(m3,6)**2+end-3)**3
        r = 2*end-6
        # Integrated logarithmic Sobolev bound for Schatten six.
        sixth = min(sixth, m3+Q(3,2)*r*((edge+1)**2+(edge+1)*r/3+Q(r*r,27)))
        norm2=min([edge+end-1]+[sum(rectangle_trace_root(h,w,end) for h,w in pair)
                                  for pair in blocks])
        y = K*norm2/d
        a = fourth/d**2
        a3 = min(K*sixth/d**3,a*y)/BETA
        # Center entire isolated two- and three-cycles in the signed formula.
        # sqrt(sixth) bounds the third power of the Schatten-six norm in L^(2k/3).
        grad2 = 4*root(sixth)*root(Q(end-2,4))
        signed2 = q**3*min(row-l**3,(C+1)*b*(1-l*l))
        two = min(a,(signed2+grad2)/d**2)
        vv=(1-l*l)*max(ZERO,b*b*(C*C+C+1)/3-(1+l*l-1/(q*q))/6)
        signed3 = q**4*max(ONE,3*vv-1+1/(q*q))
        grad3 = 6*(edge+end-1)*root(sixth)*root(Q(end-3,6))
        three = min(a3,K*(signed3+grad3)/(d**3*BETA))
        weights = [0,0,fixed_up(two/(2*BETA))]
        p,yp = fixed_up(a3),fixed_up(y)
        for j in range(3,end+1):
            weights.append((p+j-1)//j)
            p=mul_up(p,yp)
        weights[3]=min(weights[3],fixed_up(three/3))
        if end>=4:
            r=2*end-8
            # The operator-norm integrand is (edge+2+3*v/8)^3.
            z=edge+2
            step=Q(3,8)*r
            eighth=min((root(m4,4)+end-4)**4,
                       m4+2*r*(z**3+Q(3,2)*z*z*step+z*step**2+step**3/4))
            p=fixed_up(K**2*eighth/(BETA*d**4))
            for j in range(4,end+1):
                weights[j]=min(weights[j],(p+j-1)//j)
                p=mul_up(p,yp)
        prev=weights
        totals[1]+=sum(prev[start:])
        for c in range(2,end//2+1):
            nxt=[0]*(end+1)
            for k in range(2*c,end+1):
                product=sum(weights[j]*prev[k-j] for j in range(2,k-2*c+3))
                nxt[k]=(product+UNIT-1)//UNIT
            totals[c]+=sum(nxt[max(start,2*c):])
            prev=nxt
        start=end+1
    check(start==J+1, "small support cover")
    return Q(max(totals),UNIT), totals.index(max(totals))


@lru_cache(maxsize=1600)
def excess_square(b,C,y):
    """Mean squared-content excess on the top-filled continuous rectangle."""
    m=(1/b**2-1)/(C-1)

    def first(x):
        p=max(ZERO,x-y)
        return p*p*(p+3*y)/3

    def second(x):
        p=max(ZERO,x-y)
        return p**4/12+y*p**3/3

    if not m:
        return (first(C)-first(ONE))/(C-1)
    return (second(C)-second(C-m)-second(ONE)+second(ONE-m))/((C-1)*m)


@lru_cache(maxsize=192)
def jm_polynomials(l,b,C):
    """Quadratic numerators. Round coefficients up since t and t^2 are nonnegative."""
    e=1-l*l
    terms=[(ONE,(C*b)**2-2,ONE)]
    levels=sorted({ZERO,HALF,Q(3,4),C}|{Q(i,8) for i in range(8,27) if Q(i,8)<=C})
    for y in levels:
        if y>=1:
            d=b*b*e*(C-y)**2/2
        else:
            d=(C-1)*(b**4*(1-y)**3/6+b*b*e*((C+1)/2-y))
        slope=b*b*(C+(C-1)*(y+HALF))
        terms.append((1+d,slope-2,1-(C-1)/2))
        d=b*b*e*excess_square(b,C,y)
        if y<1:
            d+=b**4*(Q(1,6)-y*y+Q(4,3)*y**3-y**4/2)
        d=max(d,Q(1,6)-b*b*y*y)
        terms.append((1+d,b*b*y*y-1+Q(1,6*4096),-Q(1,6)))
    v=e*max(ZERO,b*b*excess_square(b,C,ZERO)-(1+l*l-Q(1,4096))/6)
    terms.append((1+v,-Q(2,3),-Q(1,3)))
    # Store integers separately for positive and negative interval endpoints.
    return tuple(tuple((q*SCALE).__ceil__() for q in t) for t in terms)


@lru_cache(maxsize=6000)
def jm_bound(x,l,b,C):
    count=6
    total=ZERO
    terms=jm_polynomials(l,b,C)
    variance=x*x/(12*count**2)
    for i in range(count):
        t=(2*i+1)*x/(2*count)
        a=(t*SCALE).__floor__()
        b2=((t*t+variance)*SCALE).__floor__()
        # a+1 and b2+1 remain valid upper endpoints for exact grid hits.
        value=min(c*SCALE+p*(a+(p>0))+r*(b2+(r>0)) for c,p,r in terms)
        total+=hi(Q(value,SCALE*SCALE))
    return up(total/count+2*fall_loss(x))


PADS = tuple(Q(a,10) for a in (10,11,12,13,14,15,17,19,22,26,30,36,43,52,65,80,100,140,200))


def norm_bound(q,N,J,a,b,l,h,C):
    s=max(Q(J+1),Q((a*N).__ceil__()))
    choices=[]
    rb=root(b)
    for t in (Q(1,4),Q(3,10),Q(7,20),Q(2,5),Q(9,20),Q(1,2),Q(3,5),Q(3,4),ONE):
        if t<rb or t*rb>=1:
            continue
        choices.append((C*h)**2/2*t*(t+1/(q*root_down(s)))/(1-t*rb)**2-lo(t)+fall_loss(rb/t))
    if a:
        hook=1+2*hi(geometry(l,h,C)[1]/2)
        choices.append(hook/a+hi(b)/2+fall_loss(b))
        choices.append(1-lo(a)/2+jm_bound(b,l,h,C))
        for t in PADS:
            x=t*b+1/N
            if x>=1:
                continue
            choices.append((t+1/s)*jm_bound(x,l,h,C)-lo(t)-lo(a)/2+fall_loss(1/t))
    check(bool(choices),"padding")
    return up(min(choices)),s


def support_bands():
    a,b=ZERO,Q(1,250)
    while True:
        yield a,b
        if b==1:
            return
        a,b=b,min(ONE,Q((b*106*100000//100)+1,100000))


RADII = tuple(dict.fromkeys(
    [Q(i,40) for i in (48,54,44,60,66,40,72,36,80,32,92,104,28,120)]
    +[Q(i,40) for i in range(20,122,2)]))
HALF=Q(1,2)


def tail_band(q,N,J,a,b,l,h,C,cap,share):
    kmin=max(J+1,(a*N).__ceil__())
    nloc=max(N,Q((Q(kmin)/b).__ceil__()))
    qloc=max(q,root_down(nloc))
    logc,s=norm_bound(qloc,nloc,J,a,b,l,h,C)
    coeff=exp_upper(logc)
    s=max(s,Q(J+1))
    z=up(coeff*K*K/(qloc*root_down(s)))
    M=min(HALF,cap/a) if a else HALF
    endpoints=[M*j/16 for j in range(17)]
    outstanding=set(range(16))
    best=[None]*16
    tilts=[(ONE,ZERO,ONE)]
    for v in (HALF,ONE,Q(3,2),Q(2)):
        zeta=v*a
        attenuation=1/(1+zeta+zeta*zeta/2+zeta**3/6+zeta**4/24)
        cost=v*v*b/8+v/(4*nloc)+1/(8*nloc*s)
        # Upper bound exp(v*b/4) in the Poisson prefactor.
        tilts.append((up(attenuation),up(cost),1/(1-v*b/4)))
    for w in RADII:
        if w*z>=Q(999,1000):
            continue
        H=series(w*z)
        penalty=up(coeff**2*w*w*H/(2*(qloc*BETA)**2))
        pref=up(w*coeff*root(H)*root(b)/BETA)
        loss=max(Q(2),hi(pref*(M+1/s)*s*s/(share*J)))/s
        tmin=M/4
        poisson=1+1/(s*tmin)
        if a:
            poisson*=min(ONE,root(BETA/(w*coeff*tmin*root_down(a))))
        plain=-lo(w)/2
        for attenuation,cost,extra in tilts:
            p_late=min(1+1/(s*tmin),extra*poisson)
            loss_late=min(loss,max(Q(2),hi(p_late*s*s/(share*J)))/s)
            rate=up(penalty*attenuation)
            for j in tuple(outstanding):
                x,y=endpoints[j:j+2]
                value=plain+cost+(loss if j<4 else loss_late)+max(rate*x*x-x,rate*y*y-y)
                if value<=0:
                    outstanding.remove(j)
                elif best[j] is None or value<best[j]:
                    best[j]=value
            if not outstanding:
                return True,None
    j=min(outstanding)
    return False,(a,b,j,best[j])


# Numeric portion of the supplied marked-Pieri width theorem.
def log_sum(terms):
    lo = hi = Q(0)
    for c, x in terms:
        if c:
            a, b = log_interval(x)
            lo += min(c*a, c*b)
            hi += max(c*a, c*b)
    return lo, hi


def fl(t, coeff=1):
    return coeff*t, t                 # t log(t), with 0 log(0) = 0


A = Q(10,33)
X = Q(4,9)
CUT = 800
BANDS = ((0,1,258), (1,3,256), (3,7,251), (7,14,242),
         (14,25,229), (25,40,209), (40,60,184), (60,85,151),
         (85,115,112), (115,145,64), (145,175,16), (175,200,0))


def g_terms(s):
    return [fl(1-s,-1), fl(A+s,-1), fl(A), fl(3+A), fl(3+A-s,-1),
            fl(2,-1), fl(2-s)]


def primitive(x, y, sign):
    return [fl(1+x,sign), fl(1+x-y,-sign), fl(2+A+x-y,sign),
            fl(2+A+x,-sign)]


def width_tail():
    log2 = log_interval(2)[1]
    check(4*log_sum(g_terms(Q(1,2)))[0] > log2, "small support")
    check(CUT*log_sum(g_terms(Q(49,50)))[0] > log2, "tail start")
    check((1-Q(49,50))*(3+A-Q(49,50)) <
            (A+Q(49,50))*(2-Q(49,50)), "G decreases on the tail")
    xmin = X-Q(1,CUT)
    check(xmin > (1-A)/2, "reserve left sum")
    credit = log_sum([fl(1-X,-1), fl(A+X,-1), fl(A)])[0]
    right = 0
    for left, new_right, cap in BANDS:
        check(left == right and left < new_right, "tail interval cover")
        right = new_right
        d0, d1, M = Q(left,10000), Q(right,10000), Q(cap,1000)
        s = 1-d0
        u = 1-d1-X
        raw = g_terms(s)
        if cap:
            y = (u*M-d1*A)/(u-d1)
            check(0 < y <= M <= A and d1+Q(1,CUT) < u, "column average")
            raw += primitive(u,y,1)+primitive(d1+Q(1,CUT),y,-1)
        check(log_sum(raw)[0] > log2/CUT, ("raw or height screen", left))
        if cap:
            expense = [fl(d1,-1),fl(1-d1,-1),fl(s+M),fl(xmin+M,-1),
                       fl(s,-1),fl(xmin),(d1+Q(2,CUT),2)]
            check(log_sum(expense)[1] < credit, ("matching credit", left))
    check(right == 200, "tail end")


def width_finite():
    facts = [1]
    for j in range(1,4*CUT+2):
        facts.append(j*facts[-1])

    def rise(s, j):
        return facts[s+j-1]//facts[s-1]

    @lru_cache(maxsize=65536)
    def passes(q, r):
        if r == 0:
            return True
        l = 4*q//9
        def raw(i):
            return Q(comb(r+i-1,i)*comb(2*q-2,i),comb(q,i)*comb(3*q+r-2,i))
        if raw(2*(q//2)) <= 1:
            return True
        total = Q(0)
        for i in range(2*(q//2),0,-2):
            ratio = raw(i)
            if 2*ratio <= 1:
                # The even endpoint 2 is checked separately; log convexity fills the prefix.
                check(raw(2)<=Q(1,2), ("prefix endpoint", q,r))
                break
            d, t = q-i, i-l
            check(l>=1 and t>d, ("finite tail positions",q,r,i))
            def excluded(m):
                u = (t*m-d*(r-1))//(t-d)
                if u <= 0:
                    return False
                return 2*ratio*Q(rise(q+d-1-u,t-d)*rise(2*q+r+d-1,t-d),
                                 rise(q+d-1,t-d)*rise(2*q+r+d-1-u,t-d))<=1
            lo, hi = -1, r-1
            while hi-lo>1:
                mid = (lo+hi)//2
                if excluded(mid):
                    hi=mid
                else:
                    lo=mid
            check(hi==r-1 or excluded(hi), "certified height")
            total += Q(comb(q,i)*comb(i+hi,i),comb(l+hi,l))
        return 2*total*comb(r+l-1,l) <= comb(q,l)

    for q in range(4,CUT):
        check(passes(q,10*q//33), ("width 33/10",q))
    # All q beyond the strict global ratio are already covered.
    for r in range(1,31):
        for q in range(max(r+1,3*r), (33*r+9)//10):
            check(passes(q,r), ("width 3 up to height 31", q,r))
    # At orders <= 10000 a core has r <= 99. The sharper bounded height
    # allows the same finite check with 16/5, below the all-order constant.
    for r in range(1,100):
        for q in range((16*r+4)//5, (33*r+9)//10):
            check(passes(q,r), ("width 16/5 up to height 100",q,r))


    # A numerical height-drop certificate for each remaining finite height.
    # Only successful comparisons narrow the possible width.
    envelope=[ZERO,ONE]
    for h in range(2,101):
        r=h-1
        w=(16*r-1)//5
        floor=29*h//10
        while w>floor and passes(w,r):
            w-=1
        envelope.append(max(envelope[-1],Q(w,h)))
    return tuple(envelope)


def background_checks():
    width_tail()
    finite_width_envelope()
    # The stretch integral at 601/500; monotonicity is part of the stated height drop.
    t=STRETCH
    terms=[fl(Q(2)),fl(t+1),fl(t-1),fl(t,-2),fl(2*t+1),fl(2*t+2,-1)]
    check(log_sum(terms)[1]<0,"hereditary stretch")
    check(hi(40320)<=Q(17,2)*lo(8)-8+Q(15,16),"factorial intercept")
    check((2*hi(64)+hi(2))/64<Q(1,6),"orbital monotonicity")
    syntax=ast.parse(Path(__file__).read_text(encoding="utf-8"))
    check(not any(isinstance(node,ast.Assert) for node in ast.walk(syntax)), "assert node")
    check(not any(isinstance(node,ast.Constant) and isinstance(node.value,float)
                  for node in ast.walk(syntax)), "float literal")

    def cycles(p):
        unseen=set(range(len(p)))
        count=0
        while unseen:
            j=next(iter(unseen))
            count+=1
            while j in unseen:
                unseen.remove(j)
                j=p[j]
        return count

    fourth=Counter()
    for p in permutations(range(4)):
        other=tuple(p.index((j+1)%4) for j in range(4))
        fourth[cycles(p),cycles(other)]+=1
    check(fourth=={(1,4):1,(4,1):1,(2,3):6,(3,2):6,(1,2):5,(2,1):5},
          "fourth trace Wick multiplicities")

# Each entry gives the upper endpoint of h/sqrt(n) in thousandths and J.
LOW_BANDS=(
    (640,99),(700,99),(740,99),(760,99),(780,99),(800,99),(810,99),
    (820,99),(830,99),(840,99),(850,99),(860,99),(870,99),(880,99),
    (890,104),(900,114),(910,119),(920,119),(930,124),(940,119),
    (950,114),(960,109),(970,99),(980,99),(990,99),(1000,99))
MIDDLE_BANDS=((650,109),(730,109),(780,109),(820,109),(850,109),
              (865,109),(880,109),(900,109),(920,109),(940,114),
              (960,109),(980,109),(1000,109))
UPPER_BANDS=tuple((b,115) for b in (650,730,800,850,890,930,970,1000))
INFINITE_BANDS=tuple((b,130) for b in (650,750,840,920,1000))

N1=4379


def first_possible_order(n,low,high):
    # h is integral and low <= h/sqrt(n) <= high.
    height=(low*root_down(Q(n))).__ceil__()
    return max(n,(height**2/high**2).__ceil__())


def certify_slab(N,top,bands):
    low=550
    check(Q(low,1000)**2*Q(33,10)<1 and bands[-1][0]==1000, "height endpoints")
    pieces=0
    largest=ZERO
    for high,J in bands:
        check(low<high<=1000 and 6<=J<N,"cover parameters")
        l,h=Q(low,1000),Q(high,1000)
        base=first_possible_order(N,l,h)
        q=root_down(Q(base))
        C=width_cap(l,top,h)
        head,c=small_support(q,J,l,h,C)
        check(head<1,("small supports",N,low,high,J,c,head))
        largest=max(largest,head)
        cap=flag_cap(q,l,h,C)
        start=ZERO
        for a,b in support_bands():
            check(a==start and a<b<=1,"support cover")
            start=b
            ok,_=tail_band(q,Q(base),J,a,b,l,h,C,cap,1-head)
            if ok:
                pieces+=1
                continue
            for i in range(4):
                x=a+(b-a)*i/4
                y=a+(b-a)*(i+1)/4
                ok,why=tail_band(q,Q(base),J,x,y,l,h,C,cap,1-head)
                check(ok,("large supports",N,low,high,J,a,b,i,why))
            pieces+=4
        check(start==1,"tail endpoint")
        low=high
    return pieces,largest


def main():
    background_checks()
    scaling_certificate()
    print("Scaling K={} beta={} damping={} and marked width comparisons passed.".format(K,BETA,DAMP))
    next_order=N1
    slabs=((N1,Q(68),LOW_BANDS),(4625,Q(75),MIDDLE_BANDS),
           (5626,Q(100),UPPER_BANDS),(10001,None,INFINITE_BANDS))
    for n,top,bands in slabs:
        check(n==next_order and (top is None or n<=top**2),"order cover")
        pieces,head=certify_slab(n,top,bands)
        print("n={}..{}; {} height boxes; {} support boxes; head share <= {}."
              .format(n,top**2 if top is not None else "infinity",len(bands),pieces,head))
        next_order=None if top is None else top**2+1
    check(next_order is None,"unbounded final slab")
    print("Unconditional ordinary S_n dominance for n >= {}. Improvement {}."
          .format(N1,Q(16810000,N1)))


if __name__=="__main__":
    main()
