# Dual scaling and permanental dominance for ordinary immanants of order at least 4,379

**Authors:** Peiwei Wu, Qian Peng (corresponding author: `qianpeng@student.unimelb.edu.au`)

## Summary

This repository contains the standalone preprint (`paper/main.tex`, `paper/main.pdf`) and pure-standard-library Python 3 rational verification suite (`verify_all.py`, `scripts/`) proving Lieb's 1966 permanental dominance conjecture for every ordinary immanant of $S_n$ and every complex Hermitian positive semidefinite matrix of order $n \ge 4{,}379$:

1. **Unconditional Large-Order Threshold (Theorem 1.1):** For every $n \ge 4{,}379$, every complex Hermitian PSD matrix $A \in \mathbb{C}^{n \times n}$, and every $\lambda \vdash n$,
   $$I_\lambda(A) \le \operatorname{per}(A),$$
   independent of small-order and bounded-Durfee inputs. Together with Kunisky's frontier $n \le 211$, this confines all remaining open orders for ordinary symmetric-group immanants to the $4{,}167$ integers $212 \le n \le 4{,}378$ (a $3{,}838.8\times$ reduction from the previous threshold $16{,}810{,}000$ of `doi:10.5281/zenodo.25074501`).
2. **Dimension-Independent Dual Scaling & Converse Obstruction (Theorem 1.2 & Appendix A):** For every complex Hermitian PSD correlation matrix $A$ at every order $n \ge 1$, the optimal diagonal scaling $D$ at constant $K = 39/5$ satisfies $\log\operatorname{per}(A) \ge \log\det D + \frac{31}{1000}\|C - I\|_F^2$ (as well as $(K, \beta) = (8, 1/80)$ and $(15/2, 9/1000)$), via a private-coordinate variance inequality, Gamma-mixture Laguerre Schur complement, and Wirtinger Hessian matrix inequality. Conversely, an explicit deterministic rank-three family violates $K = 4$ even at $\beta = 0$, and increasing the rank gives the necessary threshold $K \ge e^{1+\gamma_E}$.
3. **Spectral-Diameter Injective Cycle Bound & Walsh Obstruction (Theorem 1.3):** Commuting square-zero masks establish $z_\tau |F_\tau(R)| \le (\operatorname{tr} R^2)^{\ell(\tau)} L^{|\tau|-2\ell(\tau)}$ for every fixed-point-free cycle type $\tau$ and every off-diagonal completion of spectral diameter $L$ (allowing $L = K$ after scaling), accompanied by an explicit $32 \times 32$ Walsh six-cycle proving $L$ cannot be replaced by $\|R\|_{\mathrm{op}}$ alone.
4. **Shell-Free Signed Moments & Cross-Three-Cycle Character Norms (Sections 3–6):** A self-contained complex Gordon coupling, signed singleton orbit centering for transpositions and three-cycles, integrated logarithmic Sobolev bounds for Schatten moments, padded Jucys–Murphy restriction norms with an exact cross-three-cycle identity, distinct-root Maclaurin attenuation, and a Poisson point-probability tail bound eliminate Wishart probability shells completely.
5. **Marked Pieri Width $33/10$, Extremal Marginals, Middle-Window Bounds & Rank-One Downdates (Sections 7–12):**
   - All-order core width constant reduced from $4$ to $33/10$ ($16/5$ for $r \le 99$, $3$ for $r \le 30$) and raw stretch threshold tightened to $601/500$, plus exact extremal symmetric-product marginal constants $C(q,q,l) = \binom{q}{l}$, $C(q,k,1) = k$, $C(q,l+1,l) = 1 + (q-1)/(q-l)$, and $C(q,q-1,l)$.
   - Unrestricted Durfee-rank thresholds: $\delta(\lambda) \le 14$ for all $n \ge 337$, $\delta(\lambda) \le 15$ for $n \ge 451$, and $\delta(\lambda) \le 16$ for $n \ge 545$.
   - Order-$212$ criteria across the $52$ surviving candidate cores ($F \le 19/5$, $F \le 13/2$ under diameter $\le 2$, $\lambda_{\min}(A) \ge 4/7$, $\Delta(T) \le 9/10$), all-order Frobenius ball $F \le 1$, holomorphic Ornstein–Uhlenbeck linear-rank bounds ($\operatorname{rank}(A) \le n/5$ from $n = 2{,}704$, $n/4$ from $4{,}900$, $n/3$ from $14{,}400$, squares $2n/5$ from $7{,}744$), and an all-order tableau proof for every PSD rank-one downdate $D - u u^*$.

## Reproducibility

```bash
python3 -W error -I -B verify_all.py
python3 -W error -I -B -O verify_all.py
tectonic -X compile paper/main.tex
```

All five verification modules use only the Python standard library (`fractions.Fraction` exact rational arithmetic), contain zero `assert` statements (`RuntimeError`-guarded), and produce deterministic byte-identical output under both `-I -B` and `-I -B -O`.

## Contents

- `paper/main.tex` — LaTeX manuscript source
- `paper/main.pdf` — Compiled preprint
- `verify_all.py` — Master verification runner (AST 0-assert check + all 5 modules)
- `scripts/verify_threshold_4379.py` — Exact rational certificate for $n \ge 4{,}379$ (zero float literals)
- `scripts/verify_middle_window.py` — Durfee-14 ($n \ge 337$), order-$212$ criteria, Frobenius balls, direct character & rank bridges
- `scripts/verify_scaling_and_obstructions.py` — Uniform-damping scaling, bulk/spectral bounds, rank-$3$ converse, 32 exact Gram cases
- `scripts/verify_cycle_and_walsh.py` — Cycle bounds, Walsh six-cycle, character determinants, width-four thresholds $250{,}000$ & $57{,}600$
- `scripts/verify_width_and_marginals.py` — Width $33/10$, stretch root, Durfee $15/16$, 1,028 product-marginal tests, downdates
- `CITATION.cff`, `.zenodo.json`, `SHA256SUMS.txt`, `LICENSE` — Metadata, checksums, and MIT license
