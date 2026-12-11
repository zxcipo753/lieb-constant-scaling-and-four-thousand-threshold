#!/usr/bin/env python3
"""Exact finite certificates and product-tensor adversarial tests. Python 3 stdlib."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import comb, factorial, prod
from random import Random


def require(value, label):
    if not value:
        raise RuntimeError(str(label))


def falling(x, k):
    return factorial(x) // factorial(x-k)


# Directed log enclosures. Fixed-point rounding after summing an atanh series.
SCALE = 10**17


def round_interval(lo, hi):
    return (F(lo*SCALE // 1, SCALE), F(-((-hi*SCALE) // 1), SCALE))


def unit_log(x):
    t = (x-1)/(x+1)
    v = sum((2*t**(2*j+1)/(2*j+1) for j in range(22)), F(0))
    error = 2*t**45/(45*(1-t*t))
    return round_interval(v, v+error)


@lru_cache(maxsize=2048)
def log_bounds(x):
    x = F(x)
    require(x > 0, "log domain")
    shift = x.numerator.bit_length()-x.denominator.bit_length()
    reduced = x/F(2)**shift
    if reduced < 1:
        shift -= 1
        reduced *= 2
    require(1 <= reduced <= 2, "binary log reduction")
    lo, hi = unit_log(reduced)
    a, b = unit_log(F(2))
    return lo+min(shift*a, shift*b), hi+max(shift*a, shift*b)


def log_sum(terms):
    lo = hi = F(0)
    for c, x in terms:
        if c:
            a, b = log_bounds(x)
            lo += min(c*a, c*b)
            hi += max(c*a, c*b)
    return lo, hi


def fl(t, coeff=1):
    return coeff*t, t                 # t log(t), with 0 log(0) = 0


A = F(10,33)
X = F(4,9)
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
    log2 = log_bounds(2)[1]
    require(4*log_sum(g_terms(F(1,2)))[0] > log2, "small support")
    require(CUT*log_sum(g_terms(F(49,50)))[0] > log2, "tail start")
    require((1-F(49,50))*(3+A-F(49,50)) <
            (A+F(49,50))*(2-F(49,50)), "G decreases on the tail")
    xmin = X-F(1,CUT)
    require(xmin > (1-A)/2, "reserve left sum")
    credit = log_sum([fl(1-X,-1), fl(A+X,-1), fl(A)])[0]
    right = 0
    for left, new_right, cap in BANDS:
        require(left == right and left < new_right, "tail interval cover")
        right = new_right
        d0, d1, M = F(left,10000), F(right,10000), F(cap,1000)
        s = 1-d0
        u = 1-d1-X
        raw = g_terms(s)
        if cap:
            y = (u*M-d1*A)/(u-d1)
            require(0 < y <= M <= A and d1+F(1,CUT) < u, "column average")
            raw += primitive(u,y,1)+primitive(d1+F(1,CUT),y,-1)
        require(log_sum(raw)[0] > log2/CUT, ("raw or height screen", left))
        if cap:
            expense = [fl(d1,-1),fl(1-d1,-1),fl(s+M),fl(xmin+M,-1),
                       fl(s,-1),fl(xmin),(d1+F(2,CUT),2)]
            require(log_sum(expense)[1] < credit, ("matching credit", left))
    require(right == 200, "tail end")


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
            return F(comb(r+i-1,i)*comb(2*q-2,i),comb(q,i)*comb(3*q+r-2,i))
        if raw(2*(q//2)) <= 1:
            return True
        total = F(0)
        for i in range(2*(q//2),0,-2):
            ratio = raw(i)
            if 2*ratio <= 1:
                # The even endpoint 2 is checked separately; log convexity fills the prefix.
                require(raw(2)<=F(1,2), ("prefix endpoint", q,r))
                break
            d, t = q-i, i-l
            require(l>=1 and t>d, ("finite tail positions",q,r,i))
            def excluded(m):
                u = (t*m-d*(r-1))//(t-d)
                if u <= 0:
                    return False
                return 2*ratio*F(rise(q+d-1-u,t-d)*rise(2*q+r+d-1,t-d),
                                 rise(q+d-1,t-d)*rise(2*q+r+d-1-u,t-d))<=1
            lo, hi = -1, r-1
            while hi-lo>1:
                mid = (lo+hi)//2
                if excluded(mid):
                    hi=mid
                else:
                    lo=mid
            require(hi==r-1 or excluded(hi), "certified height")
            total += F(comb(q,i)*comb(i+hi,i),comb(l+hi,l))
        return 2*total*comb(r+l-1,l) <= comb(q,l)

    for q in range(4,CUT):
        require(passes(q,10*q//33), ("width 33/10",q))
    # All q beyond the strict global ratio are already covered.
    for r in range(1,31):
        for q in range(max(r+1,3*r), (33*r+9)//10):
            require(passes(q,r), ("width 3 up to height 31", q,r))
    # At orders <= 10000 a core has r <= 99. The sharper bounded height
    # allows the same finite check with 16/5, below the all-order constant.
    for r in range(1,100):
        for q in range((16*r+4)//5, (33*r+9)//10):
            require(passes(q,r), ("width 16/5 up to height 100",q,r))


def parts(size, cap, rows):
    if not size:
        yield ()
    elif rows:
        for k in range(min(size,cap),0,-1):
            for p in parts(size-k,k,rows-1):
                yield (k,)+p


def degree(shape):
    a=[v+len(shape)-1-i for i,v in enumerate(shape)]
    num=factorial(sum(shape))*prod(u-v for j,u in enumerate(a) for v in a[j+1:])
    den=prod(factorial(v) for v in a)
    require(num%den==0,"hook dimension")
    return num//den


def floor_212():
    for side in range(2,5):
        area = side*side
        square_degree = degree((side,)*side)
        for m in range(area+1):
            for nu in parts(m,side,side):
                padded = nu+(0,)*(side-len(nu))
                complement = tuple(side-v for v in reversed(padded) if v<side)
                density = F(factorial(m)*falling(area,m)*degree(complement),
                            square_degree*degree(nu))
                content_product = prod(area-(j-i)**2 for i,row in enumerate(nu,1)
                                       for j in range(1,row+1))
                require(density==content_product,"rectangular restriction identity")
    n, h = 212, 14
    cores = []
    for eta in parts(16,16,h):
        p=tuple(h+v for v in eta+(0,)*(h-len(eta)))
        q,b=p[:2]
        i=2*(b//2)
        if comb(13+i-1,i)*comb(q+b-2,i)>comb(q,i)*comb(2*q+13+b-2,i):
            cores.append(p)
    require(len(cores)==74,"raw 212 core count")
    remaining=Counter((p[0],p[1]) for p in cores if not
                      (p[0]==21 or (p[0] in (15,17,19) and p[1]<p[0])))
    require(remaining=={(16,16):7,(17,17):14,(18,18):15,(19,19):10,
                        (20,20):5,(22,22):1}, "inherited width classes")
    f=min(degree(p) for p in cores)
    require(f==degree((16,16)+(15,)*12), "minimum degree")
    d,s=F(29,50),F(21,50)
    N,M=h*h,(h-2)**2
    coefficient=F(0)
    for m in range(2,M+3):
        share=F(falling(M,m-2)*(2*h-1)**2,falling(n,m))*F(N,M)**(m-2)
        require(0<share<=1,"induced character share")
        coefficient+=share*F(comb(n,m),comb(n,2))*s**(m-2)*d**(n-m)
    cap=F(factorial(n),f*f)
    require(coefficient*F(101,100)**2/2>cap*s**n,"spectral floor at 212")


def trim_combinatorics():
    def weight(J, cols):
        return prod((F(a-b+1,a-b) for a in J for b in cols if b not in J),
                    start=F(1))
    for b in range(1,7):
        for heights in combinations_with_replacement(range(1,4), b):
            excess=[h-1 for h in heights[::-1]]
            cols=tuple(j-excess[j] for j in range(b))
            for l in range(b+1):
                for K in combinations(cols,l):
                    if not weight(K,cols):
                        continue
                    rest=[c for c in cols if c not in K]
                    y=[b-c-(len(rest)-1-a) for a,c in enumerate(rest)]
                    for p in range(len(rest)+1):
                        e=F(0)
                        for ix in combinations(range(len(rest)),p):
                            D=tuple(rest[a] for a in ix)
                            J=tuple(sorted(K+D))
                            require(weight(J,cols)*weight(K,J)==weight(K,cols)*weight(D,rest),
                                    "Pieri slice telescoping")
                            e+=weight(D,rest)*prod(b-c for c in D)
                        expansion=sum(prod(y[a]+p-1-v for v,a in enumerate(ix))
                                      for ix in combinations(range(len(rest)),p))
                        bound=comb(b-l,p)*prod(l+p-j+excess[j] for j in range(p))
                        require(e==expansion and e<=bound,"factorial coefficient")


def add_shape(p):
    for i in range(len(p)+1):
        a=p[i] if i<len(p) else 0
        if not i or p[i-1]>a:
            yield p[:i]+(a+1,)+p[i+1:]


def downdate_tests():
    for n in range(2,45):
        for x in (F(1,n),F(7,8*n),F(1,3*n)):
            vals=[F(1)]
            for j in range(n):
                vals.append(vals[-1]*(n-j)*x)
            tail=0
            for k in range(n,1,-1):
                new=vals[k]-tail
                require(new>=tail>=0, ("alternating tail",n,k,x))
                tail=new
    rng=Random(12401)
    for n in range(2,11):
        a=[rng.randrange(12) for _ in range(n)]
        ys=[F(x,1+sum(a)) for x in a]
        e=[F(1)]+[F(0)]*n
        for y in ys:
            for k in range(n,0,-1):
                e[k]+=y*e[k-1]
        prob={():[1]+[0]*n}
        # For each shape count tableaux with the prescribed horizontal prefix.
        for size in range(1,n+1):
            nxt={}
            for p,counts in prob.items():
                for v in add_shape(p):
                    dest=nxt.setdefault(v,[0]*(n+1))
                    for j in range(size):
                        dest[j]+=counts[j]
                    if len(v)==1:
                        dest[size]=1
            prob=nxt
        for p,counts in prob.items():
            f=degree(p)
            require(counts[0]==f, "tableau count")
            increments=[counts[k-1]-counts[k] for k in range(2,n+1)]
            require(all(a>=b>=0 for a,b in zip(increments,increments[1:])),
                    "first departure injection")
            gap=sum((-1)**k*factorial(k)*e[k]*(1-F(counts[k],f)) for k in range(n+1))
            require(gap>=0, ("unequal downdate",p))
    require(sum(F(3**i,factorial(i)) for i in range(5))>12,"exponential tail")


def stretch_test():
    def terms(t):
        return [fl(2),fl(t+1),fl(t-1),fl(t,-2),fl(2*t+1),fl(2*t+2,-1)]
    require(log_sum(terms(F(1201895618,10**9)))[0]>0 and
            log_sum(terms(F(1201895619,10**9)))[1]<0 and
            log_sum(terms(F(601,500)))[1]<0, "raw stretch root")


def width_three_obstruction():
    a, u, x = F(1,3), F(1,4), F(473,1000)
    adverse = [fl(1+a),fl(a,-1),fl(2-u),fl(1-u,-1),
               fl(2+a-u),fl(3+a-u,-1)]
    require(log_sum(adverse)[0] > F(1,500), "flat full strip has positive defect")
    balance = [fl(x,-1),fl(1-x,-1),fl(a+x,-1),fl(a),
               fl(u+x),fl(1+u,-1)]
    slope = log_bounds((1-x)*(u+x)/(x*(a+x)))
    require(log_sum(balance)[1]+max(abs(v) for v in slope)<-F(13,1000),
            "even optimal full-strip price has exponential loss at width three")


def full_strip_width(q, r):
    def raw(i):
        return F(comb(r+i-1,i)*comb(2*q-2,i),comb(q,i)*comb(3*q+r-2,i))

    if raw(q-q%2) <= 1:
        return 0
    require(q%2==0, ("odd width needs its raw certificate",q,r))
    theta = 1-max(raw(2),raw(q-2))
    require(0<theta<1, ("proper even strips",q,r))
    raw_full = raw(q)
    credits = [F(comb(q,l),comb(r+l-1,l)) for l in range(q+1)]

    def certify(lower, upper):
        # Each lower/upper pair encloses decreasing integral column excesses.
        nums = []
        dens = []
        for j, m in enumerate(lower,1):
            if m:
                nums.append((q+j-2-m)*(2*q+r+j-2))
                dens.append((q+j-2)*(2*q+r+j-2-m))
        ratio = raw_full*F(prod(nums),prod(dens))
        if ratio <= 1:
            return 1
        cover = credits[q]
        inverse_price = F(1)
        for j,m in enumerate(upper[:-1],1):
            inverse_price *= F(q-j+1,q-j+1+m)
            cover += credits[q-j]*inverse_price
        top = F(prod(q+j-2-m for j,m in enumerate(lower,1)),
                prod(q+j-1-m for j,m in enumerate(lower,1)))
        if theta*cover >= top*(1-(1-theta)/ratio):
            return 1
        require(lower!=upper, ("uncertified full strip",q,r,lower))
        # Split at a column that shrinks both enclosures. Taking the maximum
        # affects runtime only; both possible integer values are covered.
        choices=[]
        for j in range(q):
            if lower[j]<upper[j]:
                middle=(lower[j]+upper[j])//2
                cut_upper=sum(max(0,x-middle) for x in upper[j:])
                cut_lower=sum(max(0,middle+1-x) for x in lower[:j+1])
                choices.append((min(cut_upper,cut_lower),cut_upper+cut_lower,-j))
        j=-max(choices)[2]
        middle=(lower[j]+upper[j])//2
        left=upper[:j]+[min(x,middle) for x in upper[j:]]
        right=[max(x,middle+1) for x in lower[:j+1]]+lower[j+1:]
        return 1+certify(lower,left)+certify(right,upper)

    return certify([0]*q,[r-1]*q)


def bounded_durfee():
    total=0
    for r, first_width, first_order in ((13,27,365),(14,31,451),(15,35,545)):
        require((r+1)*(first_width-1)+1==first_order,"Durfee area cutoff")
        for q in range(first_width,3*r):
            total+=full_strip_width(q,r)
    return total


def marginal_bounds(q,k,l):
    """Lower witness, rigorous upper bound; both are independent of a test state."""
    if k==l or l==0:
        return F(1),F(1)
    m,d=q-l,q-k
    rank=comb(q,l)
    t=min(l,m)
    def overlap(j):
        return F(comb(m-j,d),comb(m,d)) if m-j>=d else F(0)
    lower=sum((comb(q,j)-(comb(q,j-1) if j else 0))*overlap(j) for j in range(t+1))
    capacity=rank
    upper=F(0)
    for j in range(m+1):
        take=min(capacity,comb(q-2+j,j))
        upper+=take*overlap(j)
        capacity-=take
    require(capacity==0,"coherent eigenspace multiplicities")
    if d==1:
        upper=F(sum(min(rank,comb(q,j)) for j in range(m)),m)
    require(1<=lower<=upper<=rank,"marginal bracket")
    if l==1 or k in (q,q-1,l+1):
        require(lower==upper,"sharp marginal slice")
    return lower,upper


@lru_cache(maxsize=128)
def occupations(n,d):
    if d==1:
        return ((n,),)
    return tuple((a,)+b for a in range(n+1) for b in occupations(n-a,d-1))


@lru_cache(maxsize=8192)
def multiplicity(a):
    return factorial(sum(a))//prod(factorial(i) for i in a)


def plus(a,b):
    return tuple(x+y for x,y in zip(a,b))


def word_amplitudes(vectors):
    # q! times the amplitude of an ordered tensor word. Gaussian integers.
    d=len(vectors[0])
    coeff={(0,)*d:(1,0)}
    for row in vectors:
        dest={}
        for a,(u,v) in coeff.items():
            for j,(x,y) in enumerate(row):
                if x or y:
                    b=a[:j]+(a[j]+1,)+a[j+1:]
                    s,t=dest.get(b,(0,0))
                    dest[b]=s+u*x-v*y,t+u*y+v*x
        coeff=dest
    return {a:(u*prod(factorial(t) for t in a),v*prod(factorial(t) for t in a))
            for a,(u,v) in coeff.items()}


def density(q,k,d,amp):
    modes=occupations(k,d)
    rest=occupations(q-k,d)
    vectors={a:[amp.get(plus(a,b),(0,0)) for b in rest] for a in modes}
    mult=[multiplicity(b) for b in rest]
    gram={}
    for i,a in enumerate(modes):
        for b in modes[i:]:
            real=imag=0
            for (x,y),(z,t),h in zip(vectors[a],vectors[b],mult):
                real+=h*(x*z+y*t)
                imag+=h*(y*z-x*t)
            gram[a,b]=real,imag
            gram[b,a]=real,-imag
    return gram


def is_psd(B):
    """Exact symmetric fraction-free elimination, including singular pivots."""
    n=len(B)
    prev=1
    for k in range(n):
        pivot=B[k][k]
        if pivot<0:
            return False
        if pivot==0:
            if any(B[k][j] for j in range(k+1,n)):
                return False
            continue
        for i in range(k+1,n):
            for j in range(i,n):
                z=pivot*B[i][j]-B[k][i]*B[k][j]
                # Exact Bareiss divisions also after skipping null rows.
                v,rem=divmod(z,prev)
                require(not rem,"Hermitian elimination division")
                B[i][j]=B[j][i]=v
        prev=pivot
    return True


def test_tensor(q,k,l,d,grams,constant):
    # In the mean of ordered words for each occupation, the identity metric
    # is diagonal with entries 1/multiplicity. Split l and k-l into two blocks.
    basis=list(product(occupations(l,d),occupations(k-l,d)))
    n=len(basis)
    B=[[0]*(2*n) for _ in range(2*n)]
    mult=factorial(k-l)
    for i,(a,b) in enumerate(basis):
        ab=plus(a,b)
        left=mult//multiplicity(b)*constant.numerator
        for j in range(i,n):
            c,e=basis[j]
            x,y=grams[k][ab,plus(c,e)]
            real=-mult*constant.denominator*x
            imag=-mult*constant.denominator*y
            if b==e:
                s,t=grams[l][a,c]
                real+=left*s
                imag+=left*t
            B[i][j]=B[j][i]=B[n+i][n+j]=B[n+j][n+i]=real
            B[i][n+j]=B[n+j][i]=-imag
            B[n+i][j]=B[j][n+i]=imag
    return is_psd(B)


def circle_frame(q):
    # Each complex orthogonal pair has equal lengths and scalar frame operator.
    rows=[]
    for j in range(q//2):
        a,b,c=1+j,2-j,1
        rows.extend([[(a,b),(c,0)],[(-c,0),(a,-b)]])
    return rows


def coalescent_probe(q, k, l):
    """Exact trace on the coherent probe for v_i = x + e_i/1000."""
    m, d = q-l, q-k
    z = F(1,10**6)
    value = F(0)
    for s in range(min(l,m)+1):
        multiplicity_s = comb(q,s)-(comb(q,s-1) if s else 0)
        gram = marked = F(0)
        for a in range(s,m+1):
            weight = (z**a * comb(m-s,a-s)*comb(q-a-s,m-a)
                      / falling(m,a))
            gram += weight
            if m-a >= d:
                marked += weight*F(comb(m-a,d),comb(m,d))
        require(gram>0, "independent near-collinear factors")
        value += multiplicity_s*marked/gram
    return value


def stress_tensors():
    rng=Random(711223)
    count=0
    for q in range(3,9):
        random_rows=[[(rng.randrange(1,5),rng.randrange(-2,3)),
                      (rng.randrange(-3,4),rng.randrange(1,4))] for _ in range(q)]
        cases=[("random complex",random_rows),
               ("nearly parallel",[[(1000,0),(j-3,(j*j)%5)] for j in range(q)]),
               ("collinear",[[(j+1,1),(0,0)] for j in range(q)]),
               ("phased coordinate repeats",[[((1,j) if j%2==0 else (0,0)),
                                               ((0,0) if j%2==0 else (j,-1))]
                                              for j in range(q)])]
        if not q%2:
            cases.append(("tight frame",circle_frame(q)))
        if q%2:
            tight=[[(1,0),(0,0)],[(1,0),(0,0)],[(0,0),(1,1)]]
            tight+=([[(1,0),(0,0)],[(0,0),(0,1)]]*((q-3)//2))
            cases.append(("weighted tight frame",tight))
        for label,rows in cases:
            amp=word_amplitudes(rows)
            grams=[density(q,k,2,amp) for k in range(q+1)]
            for k in range(1,q+1):
                for l in range(k+1):
                    _,u=marginal_bounds(q,k,l)
                    require(test_tensor(q,k,l,2,grams,u),(label,q,k,l))
                    count+=1
        # Dense complex factors in three modes; repeated inversions
        # are unnecessary at k=q because the norm is exactly the Schmidt rank.
        d=3
        rows=[[(rng.randrange(1,6),rng.randrange(-3,4)) for _ in range(d)]
              for _ in range(q)]
        amp=word_amplitudes(rows)
        ks=(1,2,3)
        grams={k:density(q,k,d,amp) for k in ks}
        for k,l in ((2,1),(3,1),(3,2)):
            require(test_tensor(q,k,l,d,grams,marginal_bounds(q,k,l)[1]),
                    ("three modes",q,k,l))
            count+=1
        # For q distinct orthogonal factors, rho_k is a scalar orthoprojector.
        # Its support lies in the l-occupation support tensored with the identity.
        for k in range(1,q+1):
            for l in range(k+1):
                orth=F(comb(q,l),comb(q,k))
                require(orth<=marginal_bounds(q,k,l)[1],("orthogonal",q,k,l))
                if k==q:
                    require(orth==comb(q,l),"orthogonal endpoint equality")
                count+=1
                if l:
                    lower, upper = marginal_bounds(q,k,l)
                    probe = coalescent_probe(q,k,l)
                    require(lower-F(comb(q,l),10000) < probe <= upper,
                            ("full-span coalescence",q,k,l))
                    count+=1
    # Negative controls exercise the matrix test, including a singular pivot.
    require(not is_psd([[0,1],[1,0]]),"zero-pivot negative control")
    q=3
    rows=[[(1,0),(0,0),(0,0)],[(0,0),(0,1),(0,0)],[(0,0),(0,0),(1,1)]]
    amp=word_amplitudes(rows)
    grams={k:density(q,k,3,amp) for k in (1,3)}
    require(test_tensor(3,3,1,3,grams,F(3)) and
            not test_tensor(3,3,1,3,grams,F(299,100)),"full-rank negative control")
    # Check the coherent witness independently on an actual nondiagonal tensor.
    rows=[[(1000,0)]+[((0,1) if j==i else (0,0)) for j in range(3)] for i in range(3)]
    amp=word_amplitudes(rows)
    grams={k:density(3,k,4,amp) for k in (1,2)}
    require(coalescent_probe(3,2,1)>F(199,100) and
            test_tensor(3,2,1,4,grams,F(2)) and
            not test_tensor(3,2,1,4,grams,F(199,100)), "interior negative control")
    return count


def ou_thresholds():
    # H_(r-1)-log(r) increases to Euler's constant; H_j-log(j) decreases.
    H=sum((F(1,j) for j in range(1,1025)),F(0))
    require(H-log_bounds(1024)[0]<F(2311,4000),"harmonic upper bound")
    require(log_bounds(F(27183,10000))[0]>1,"upper enclosure of e")
    C=F(33,10)
    require(F(55,100)**2*C<1,"core shape grid begins below 1/sqrt(C)")
    def g(p,h):
        return log_sum([(1-F(j,p),1+h/j) for j in range(1,p)])[1]
    def target(a,n):
        return (1+a-F(1,n))*log_bounds(1+1/a)[0]-1-F(2311,4000)
    general=[(F(1,7),49,22),(F(1,6),57,20),(F(1,5),65,17),
             (F(1,4),83,14),(F(1,3),129,11),(F(1,2),670,9)]
    square=[(F(1,5),28,17),(F(1,4),35,14),(F(1,3),54,11),
            (F(2,5),88,10),(F(1,2),262,9)]
    for rows,squares_only in ((general,False),(square,True)):
        for a,t,p in rows:
            n=t*t
            require(p>F(27183,10000)*(1+1/(a-F(1,n))),"OU covariance")
            if squares_only:
                top=g(p,F(t))/t
            else:
                bounds=[]
                for j in range(55,100):
                    lo,hi=F(j,100),F(j+1,100)
                    bounds.append(hi*(g(p,hi*t)+(C-1)*g(p,(1/lo-lo)*t/(C-1)))/t)
                top=max(bounds)
            require(top<target(a,n),("OU rank",a,t,p))
    for h,e in ((50,F(9,25)),(100,F(29,100)),(2048,F(1,5))):
        require(g(6,F(h))/h-target(F(1),h*h)<e,("full-rank excess",h))
    c_lo, c_hi = 1-log_bounds(2)[1], 1-log_bounds(2)[0]
    lo, hi = F(34,5), F(69,10)
    require((lo-4)**2<8<(hi-4)**2 and
            log_bounds(hi)[1]+1/lo-1-lo/8 < c_lo-F(1,16) and
            c_hi+F(1,16)<F(37,100), "full-rank excess ceiling")
    sample = (F(501,1000),F(5491,1000))
    require(9*sample[0]+sample[1]==10 and
            sum(w*(log_bounds(s)[0]+1/s-1) for w,s in zip((9,1),sample))/10>F(9,25),
            "attainable excess on a full-rank Fourier example")
    ball = F(101,100)
    require(F(3,20) <= c_lo*ball**2/(1+ball**2),"small excess at order 212")
    low_harm=sum((F(1,j) for j in range(1,101)),F(0))-log_bounds(101)[1]
    g7=log_sum([(1-F(j,7),1+F(100,j)) for j in range(1,7)])[0]
    require(g7/100-(2*log_bounds(2)[1]-1-low_harm)>F(3,10),
            "original OU excess at order 10000")


if __name__=="__main__":
    width_tail()
    width_finite()
    trim_combinatorics()
    stretch_test()
    width_three_obstruction()
    print("PASS 33/10 all widths; 3 for r <= 30; 16/5 for r <= 99; raw stretch root and full-strip obstruction")
    print("PASS Durfee 14 from 365, 15 from 451, 16 from 545; checked tree nodes:",bounded_durfee())
    floor_212()
    ou_thresholds()
    print("PASS holomorphic OU thresholds for all shapes, squares and spectral excess")
    downdate_tests()
    print("PASS 212 spectral floor 29/50; 52 inherited shape candidates; downdate identities")
    print("PASS exact product-marginal stress cases:",stress_tensors())
