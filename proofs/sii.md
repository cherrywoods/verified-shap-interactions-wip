# Shapley interaction index: outside weight and proof

This note derives the coalition weight used by
[`multi_sii_bab`](../src/shap_bounds/sii_bab.py) and proves it correct. It builds
on the per-branch bound of the shared driver
([`interaction_bab.md`](interaction_bab.md)); here we establish the SII
reweighting and the closed-form *outside weight* $G$ it feeds into.

## Definition

The **Shapley interaction index** (Grabisch & Roubens, 1999) of a coalition
$T \subseteq N$ is

$$\operatorname{SII}(T) \;=\; \sum_{S \subseteq N \setminus T} \gamma(|S|)\; \delta_T v(S),
\qquad
\gamma(s) \;=\; \frac{(m - s)!\,s!}{(m + 1)!}, \quad m = |N| - |T|,$$

where $\delta_T v(S) = \sum_{W \subseteq T} (-1)^{|T| - |W|} v(S \cup W)$ is the
discrete $T$-derivative of $v$ at $S$, and $\gamma$ is the Shapley kernel over the
$m$ features outside $T$. For $|T| = 1$ it recovers the Shapley value.

## Proposition (all-coalitions form and outside weight)

Writing each coalition as $C = (C \setminus T) \cup (C \cap T)$ with
$S = C \setminus T$ and $W = C \cap T$ turns SII into the all-coalitions sum

$$\operatorname{SII}(T) \;=\; \sum_{C \subseteq N}
\gamma\!\big(|C \setminus T|\big)\,(-1)^{\,|T| - |C \cap T|}\, v(C), \tag{S}$$

so the **nonnegative outside weight** of the factorisation $(\ast)$ is
$w_{\mathrm{out}}(s) = \gamma(s)$. Hence, for a branch that includes $i_o$ and
leaves $f_o$ outside features free (with $m = n - |T|$ outside features total),
the driver's outside weight has the closed form

$$\boxed{\,G \;=\; \sum_{B \subseteq F_O} \gamma\big(i_o + |B|\big)
\;=\; \frac{i_o!\,(m - i_o - f_o)!}{(m - f_o + 1)!}.\,} \tag{G}$$

### Proof of (S)

As $S$ ranges over $N \setminus T$ and $W$ over $T$, the pair $(S, W)$ ranges
bijectively over all $C \subseteq N$ via $C = S \cup W$, with $S = C \setminus T$
and $W = C \cap T$. Substituting $v(S \cup W) = v(C)$ and $|W| = |C \cap T|$,

$$\operatorname{SII}(T) = \sum_{S \subseteq N\setminus T}\sum_{W \subseteq T}
\gamma(|S|)\,(-1)^{|T|-|W|} v(S \cup W)
= \sum_{C \subseteq N} \gamma(|C\setminus T|)\,(-1)^{|T|-|C\cap T|} v(C).$$

Since $\gamma(s) \ge 0$ and depends on $C$ only through $|C \setminus T|$, the
factorisation $(\ast)$ of the shared driver holds. $\blacksquare$

### Proof of (G)

Group the sum by $b = |B|$, of which there are $\binom{f_o}{b}$ subsets:

$$G \;=\; \sum_{b=0}^{f_o} \binom{f_o}{b}\,\gamma(i_o + b)
\;=\; \frac{1}{(m+1)!}\sum_{b=0}^{f_o} \binom{f_o}{b}\,(i_o + b)!\,(m - i_o - b)!.$$

We use the **Beta lemma** below with $a = i_o$, $f = f_o$:

> **Lemma.** For integers $0 \le a$, $0 \le f$, $a + f \le m$,
> $$\sum_{b=0}^{f}\binom{f}{b}\,(a + b)!\,(m - a - b)! \;=\; (m+1)!\,\frac{a!\,(m - a - f)!}{(m - f + 1)!}.$$

This gives $G = \dfrac{a!\,(m - a - f)!}{(m - f + 1)!}
= \dfrac{i_o!\,(m - i_o - f_o)!}{(m - f_o + 1)!}$, as claimed. $\blacksquare$

### Proof of the Lemma

Use the Beta integral $B(x, y) = \int_0^1 t^{x-1}(1-t)^{y-1}\,dt
= \frac{(x-1)!\,(y-1)!}{(x+y-1)!}$. With $x = a+b+1$, $y = m-a-b+1$ (so
$x + y - 1 = m + 1$),

$$(a+b)!\,(m-a-b)! \;=\; (m+1)!\,B(a+b+1, m-a-b+1)
\;=\; (m+1)! \int_0^1 t^{a+b}(1-t)^{m-a-b}\,dt.$$

Summing against $\binom{f}{b}$ and pulling out $t^{a}(1-t)^{m-a}$,

$$\sum_{b=0}^{f}\binom{f}{b}(a+b)!(m-a-b)!
= (m+1)!\int_0^1 t^{a}(1-t)^{m-a}\sum_{b=0}^{f}\binom{f}{b}\Big(\tfrac{t}{1-t}\Big)^{b} dt.$$

The inner sum is $\big(1 + \tfrac{t}{1-t}\big)^{f} = (1-t)^{-f}$, leaving

$$(m+1)!\int_0^1 t^{a}(1-t)^{m-a-f}\,dt
= (m+1)!\,B(a+1, m-a-f+1)
= (m+1)!\,\frac{a!\,(m-a-f)!}{(m-f+1)!}. \qquad \blacksquare$$

### Correspondence with the code

`sii_weight` computes $(\mathrm{G})$ through log-gammas for numerical stability:

```python
m = num_features - |T|
i_o, f_o = outside_counts(coalitions, targets_flat)
log_weight = gammaln(i_o + 1) + gammaln(m - i_o - f_o + 1) - gammaln(m - f_o + 2)
return exp(log_weight)          #  i_o! (m − i_o − f_o)! / (m − f_o + 1)!
```

since $\Gamma(i_o + 1) = i_o!$, $\Gamma(m - i_o - f_o + 1) = (m - i_o - f_o)!$ and
$\Gamma(m - f_o + 2) = (m - f_o + 1)!$. Feeding $G$ into the shared per-branch
bound (boxed Proposition of [`interaction_bab.md`](interaction_bab.md)) yields the
certified SII bounds; global soundness and convergence follow from that note.

## Corollary (recursive computation)

Specialising the driver's outside recursion $(2)$ to $\gamma$ gives the split
ratios used to *update* $G$ incrementally when an outside feature is split:

$$\frac{G_{\text{exclude}}}{G} = \frac{m - i_o - f_o + 1}{m - f_o + 2},
\qquad
\frac{G_{\text{include}}}{G} = \frac{i_o + 1}{m - f_o + 2},$$

obtained by dividing $(\mathrm{G})$ at $(i_o, f_o-1)$ and $(i_o+1, f_o-1)$ by
$(\mathrm{G})$ at $(i_o, f_o)$. Their sum is $1$: the outside weight is conserved
across an outside split, matching $(2)$. The Möbius transform is the degenerate
case $\gamma \to [\,\cdot = 0\,]$, where $G$ collapses to $[\,i_o = 0\,]$.
