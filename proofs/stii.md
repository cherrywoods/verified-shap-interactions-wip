# Shapley–Taylor interaction index: outside weight and proof

This note derives the coalition weight used by
[`multi_stii_bab`](../src/shap_bounds/stii_bab.py) and proves it correct. It
builds on the per-branch bound of the shared driver
([`interaction_bab.md`](interaction_bab.md)) and reuses the Beta lemma proved for
the [Shapley interaction index](sii.md).

## Definition

The **Shapley–Taylor interaction index** of order $k$ (Sundararajan, Dhamdhere &
Agarwal, 2020) assigns a value to every coalition $T$ with $1 \le |T| \le k$:

* for $|T| < k$ it is the Möbius dividend at the empty set,
  $$\operatorname{STII}(T) \;=\; \delta_T v(\varnothing) \;=\; m(T);$$
* for $|T| = k$ (the **top order**) it averages the discrete derivative over all
  subsets of the other features,
  $$\operatorname{STII}(T) \;=\; \frac{k}{n}\sum_{S \subseteq N\setminus T}
    \binom{n-1}{|S|}^{-1} \delta_T v(S),$$

with $\delta_T v(S) = \sum_{W \subseteq T} (-1)^{|T|-|W|} v(S \cup W)$ and
$n = |N|$. For $k = 1$ this is the Shapley value.

## Proposition (all-coalitions form and outside weight)

Both pieces fit the factorisation $(\ast)$ of the shared driver, with the
**nonnegative outside weight** selected by the target's size:

$$w_{\mathrm{out}}(s) \;=\;
\begin{cases}
[\,s = 0\,] & |T| < k \quad(\text{Möbius}),\\[4pt]
\dfrac{k}{n}\dbinom{n-1}{s}^{-1} & |T| = k \quad(\text{top order}).
\end{cases}$$

For a branch including $i_o$ and leaving $f_o$ outside features free, the driver's
outside weight is therefore

$$\boxed{\,G \;=\;
\begin{cases}
[\,i_o = 0\,] & |T| < k,\\[6pt]
k\,\dfrac{i_o!\,(n - 1 - i_o - f_o)!}{(n - f_o)!} & |T| = k.
\end{cases}\,} \tag{G}$$

### Proof

**Below the top order** ($|T| < k$), $\operatorname{STII}(T) = m(T)$ is the Möbius
transform, whose all-coalitions form, nonnegative outside weight $[\,s = 0\,]$,
and branch weight $G = [\,i_o = 0\,]$ are established in
[`moebius.md`](moebius.md).

**At the top order** ($|T| = k$), the same bijection $C = S \cup W$ as for SII
(with $S = C \setminus T$, $W = C \cap T$) turns the index into

$$\operatorname{STII}(T) = \sum_{C \subseteq N}
\frac{k}{n}\binom{n-1}{|C\setminus T|}^{-1}(-1)^{|T|-|C\cap T|} v(C),$$

so $w_{\mathrm{out}}(s) = \tfrac{k}{n}\binom{n-1}{s}^{-1} \ge 0$, depending on $C$
only through $|C \setminus T|$ — the factorisation $(\ast)$ holds. Summing over the
free outside subsets and writing $\binom{n-1}{s}^{-1} = \frac{s!\,(n-1-s)!}{(n-1)!}$,

$$G = \sum_{b=0}^{f_o}\binom{f_o}{b}\frac{k}{n}\binom{n-1}{i_o+b}^{-1}
= \frac{k}{n\,(n-1)!}\sum_{b=0}^{f_o}\binom{f_o}{b}\,(i_o+b)!\,(n-1-i_o-b)!.$$

Apply the **Beta lemma** (proved in [`sii.md`](sii.md)) with $a = i_o$, $f = f_o$
and $m = n - 1$:

$$\sum_{b=0}^{f_o}\binom{f_o}{b}(i_o+b)!\,(n-1-i_o-b)!
= n!\,\frac{i_o!\,(n-1-i_o-f_o)!}{(n-f_o)!}.$$

Hence, using $\frac{k}{n\,(n-1)!}\cdot n! = \frac{k}{n}\cdot n = k$,

$$G = k\,\frac{i_o!\,(n-1-i_o-f_o)!}{(n-f_o)!}. \qquad\blacksquare$$

### Correspondence with the code

`stii_weight(order)` returns exactly $(\mathrm{G})$, branching on the target size:

```python
top = exp( log(order)
           + gammaln(i_o + 1)                       #  i_o!
           + gammaln(num_features - i_o - f_o)       #  (n − 1 − i_o − f_o)!
           - gammaln(num_features - f_o + 1) )       #  (n − f_o)!
contributes  = (i_o == 0.0)                          #  Möbius indicator, |T| < k
is_top_order = (targets_flat.sum(-1) == order)       #  |T| = k
return where(is_top_order, top, contributes)
```

since $\Gamma(n - i_o - f_o) = (n-1-i_o-f_o)!$ and $\Gamma(n - f_o + 1) =
(n - f_o)!$. Feeding $G$ into the shared per-branch bound (boxed Proposition of
[`interaction_bab.md`](interaction_bab.md)) yields the certified STII bounds, with
global soundness and convergence from that note. The driver restricts targets to
$|T| \le k$ (`multi_stii_bab` raises otherwise), matching the index's domain.

## Corollary (recursive computation)

At the top order the split ratios for incrementally updating $G$ across an outside
split follow from $(\mathrm{G})$ (dividing the children $(i_o, f_o-1)$ and
$(i_o+1, f_o-1)$ by the parent):

$$\frac{G_{\text{exclude}}}{G} = \frac{n - 1 - i_o - f_o + 1}{n - f_o + 1},
\qquad
\frac{G_{\text{include}}}{G} = \frac{i_o + 1}{n - f_o + 1},$$

which sum to $1$ — the outside weight is conserved across the split, as required
by recursion $(2)$ of the driver. Below the top order $G = [\,i_o = 0\,]$ behaves
as in the Möbius case: an included outside feature zeroes the contribution.
