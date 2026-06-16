# Möbius transform: outside weight and proof

This note derives the coalition weight used by
[`multi_moebius_bab`](../src/shap_bounds/moebius_bab.py) and proves it correct.
It relies on the per-branch bound of the shared driver
([`interaction_bab.md`](interaction_bab.md)); here we only establish the Möbius
*outside weight* and the reweighting that feeds into it.

## Definition

The **Möbius transform** (Harsanyi dividend) of a coalition $T \subseteq N$ is

$$m(T) \;=\; \sum_{S \subseteq T} (-1)^{\,|T| - |S|}\, v(S).$$

It is the basic building block of the Shapley interaction indices: each is a
reweighted aggregate of Möbius dividends.

## Proposition (all-coalitions form and outside weight)

$m(T)$ is the all-coalitions sum

$$m(T) \;=\; \sum_{C \subseteq N} [\,C \subseteq T\,]\,(-1)^{\,|T| - |C|}\, v(C)
\;=\; \sum_{C \subseteq N} (-1)^{\,|T| - |C \cap T|}\; w_{\mathrm{out}}\!\big(|C \setminus T|\big)\, v(C), \tag{M}$$

with the **nonnegative outside weight**

$$w_{\mathrm{out}}(s) \;=\; [\,s = 0\,].$$

Consequently, for a branch that includes $i_o$ and leaves $f_o$ outside features
free, the driver's outside weight is

$$G \;=\; \sum_{B \subseteq F_O} w_{\mathrm{out}}(i_o + |B|) \;=\; [\,i_o = 0\,]. \tag{G}$$

### Proof

A coalition $C$ contributes to $m(T)$ iff $C \subseteq T$, i.e. iff $C \setminus T
= \varnothing$, i.e. iff $|C \setminus T| = 0$. When it does, $C = C \cap T$ so
$|C| = |C \cap T|$ and its sign is $(-1)^{|T| - |C \cap T|}$. This is exactly
$(\mathrm{M})$ with $w_{\mathrm{out}}(s) = [s = 0]$, which is nonnegative and
depends on $C$ only through $|C \setminus T|$ — so the factorisation $(\ast)$ of
the shared driver holds.

For $(\mathrm{G})$: $w_{\mathrm{out}}(i_o + |B|) = [\,i_o + |B| = 0\,]$ is nonzero
only when $i_o = 0$ **and** $B = \varnothing$. The empty $B$ always exists, so the
sum is $1$ when $i_o = 0$ and $0$ otherwise, i.e. $G = [\,i_o = 0\,]$.
$\blacksquare$

### Correspondence with the code

`moebius_weight` returns precisely $(\mathrm{G})$:

```python
included_outside, _ = outside_counts(coalitions, targets_flat)   # i_o
return (included_outside == 0.0)                                  # [ i_o = 0 ]
```

Feeding $G = [\,i_o = 0\,]$ into the shared per-branch bound (boxed Proposition of
[`interaction_bab.md`](interaction_bab.md)) gives the certified Möbius bounds, and
the global soundness and convergence argument there applies unchanged.

## Corollary (the branch behaviour)

Because $w_{\mathrm{out}}$ is an indicator, the recursion $(2)$ of the driver
degenerates usefully:

* **An included outside feature kills the branch.** Once $i_o \ge 1$ we have
  $G = 0$: no coalition $C \subseteq T$ survives, so the branch contributes $0$ to
  $m(T)$ forever after — splitting it further is pointless.
* **While a target feature is free** ($|F| > 0$) the branch contributes only the
  slack $2^{|F|-1}(L - U) \le 0$ to the lower bound (and its mirror to the upper),
  because $p = q = 2^{|F|-1}$ and $G \in \{0, 1\}$.
* **Once $T$ is fully fixed and no outside feature is included** ($|F| = 0$,
  $i_o = 0$), the branch pins down the single coalition $C = I \subseteq T$ and
  contributes $(-1)^{|T| - |I|} v(C)$ exactly when its value box is a point — the
  defining terms of $m(T)$.
