# Branch-and-bound for interaction indices: the shared box bound

This note proves the correctness of the shared driver
[`interaction_bab`](../src/shap_bounds/interaction_bab.py), which bounds any
interaction index of the form

$$\operatorname{index}(T) \;=\; \sum_{C \subseteq N} \operatorname{weight}(C, T)\, v(C)$$

by partitioning the coalition lattice and bounding each part. The three
implemented indices — the [Möbius transform](moebius.md), the
[Shapley interaction index](sii.md), and the
[Shapley–Taylor interaction index](stii.md) — differ *only* in a single
nonnegative *outside weight*; everything below is what they share. Each index
note proves its own outside-weight closed form and cites the proposition stated
here for global soundness.

## Setup and notation

Let $N = \{1, \dots, n\}$ be the features and $v : 2^N \to \mathbb{R}$ the value
function. Fix a **target coalition** $T \subseteq N$. We assume the index can be
written as a sum over *all* coalitions $C \subseteq N$ whose weight **factorises**
into a Möbius sign over the features of $T$ times an outside weight over the
features not in $T$:

$$\operatorname{weight}(C, T) \;=\; (-1)^{\,|T| - |C \cap T|}\; w_{\mathrm{out}}\!\big(|C \setminus T|\big),
\qquad w_{\mathrm{out}}(s) \ge 0. \tag{$\ast$}$$

The two structural assumptions are: (i) the sign depends on $C$ only through
$|C \cap T|$, and (ii) the outside weight is **nonnegative** and depends on $C$
only through the *size* $|C \setminus T|$. The Möbius transform, SII and STII all
satisfy $(\ast)$ (proved in their notes).

A **branch** (box) fixes some features *in*, some *out*, and leaves the rest
*free*; it represents the set of coalitions agreeing with the fixed features. For
the target $T$ we split the features a branch touches into:

* among $T$:  $I$ fixed *in*, $E$ fixed *out*, $F$ *free*  ($|T| = |I| + |E| + |F|$);
* outside $T$:  $i_o$ fixed *in*, $f_o$ *free*, the rest *out*.

A coalition $C$ in the branch is determined by a free choice $A \subseteq F$ and
$B \subseteq F_O$ (the free in/outside features it includes):

$$C \cap T = I \cup A, \quad C \setminus T = (\text{the } i_o \text{ fixed-in features}) \cup B,
\qquad A \subseteq F,\; B \subseteq F_O .$$

Write $C_{A,B}$ for this coalition and $[L, U]$ for a (LiRPA) bound on $v$ over
the whole branch box, so $v(C_{A,B}) \in [L, U]$ for every $A, B$.

## Proposition (per-branch contribution bound)

Let

$$G \;=\; \sum_{B \subseteq F_O} w_{\mathrm{out}}\!\big(i_o + |B|\big) \;\ge\; 0,
\qquad
\begin{aligned}
p &= \#\{A \subseteq F : |T| - |I| - |A| \text{ even}\},\\
q &= \#\{A \subseteq F : |T| - |I| - |A| \text{ odd}\}.
\end{aligned}$$

Then the branch's contribution $X = \sum_{A \subseteq F}\sum_{B \subseteq F_O}
\operatorname{weight}(C_{A,B}, T)\, v(C_{A,B})$ to $\operatorname{index}(T)$ satisfies

$$\boxed{\;G\,(p\,L - q\,U) \;\le\; X \;\le\; G\,(p\,U - q\,L).\;}$$

Moreover $p$ and $q$ are fixed by the two quantities the code tracks,

$$p + q = 2^{|F|} \;(=\texttt{num\_relevant}),
\qquad
p - q = \begin{cases}(-1)^{|T| - |I|} & |F| = 0,\\[2pt] 0 & |F| > 0,\end{cases}
\;(=\texttt{net\_sign}). \tag{1}$$

### Proof

Substituting $(\ast)$ and $|C_{A,B} \cap T| = |I| + |A|$,
$|C_{A,B} \setminus T| = i_o + |B|$,

$$X \;=\; \sum_{A \subseteq F}\sum_{B \subseteq F_O}
(-1)^{\,|T| - |I| - |A|}\; w_{\mathrm{out}}(i_o + |B|)\; v(C_{A,B}).$$

The coefficient of $v(C_{A,B})$ factorises as $\sigma(A)\,\omega(B)$ with
$\sigma(A) = (-1)^{|T|-|I|-|A|} \in \{+1, -1\}$ and
$\omega(B) = w_{\mathrm{out}}(i_o + |B|) \ge 0$. Hence the sign of every
coefficient is exactly $\sigma(A)$, and the total positive- and negative-signed
coefficient *mass* is

$$\sum_{A:\,\sigma(A)=+1}\ \sum_{B} \omega(B) = p\,G,
\qquad
\sum_{A:\,\sigma(A)=-1}\ \sum_{B} \omega(B) = q\,G,$$

because $\sum_{B \subseteq F_O}\omega(B) = G$ for *each* fixed $A$. A weighted sum
of values in $[L, U]$ with nonnegative weights summing to $p\,G$ on the $+$ terms
and $q\,G$ on the $-$ terms is minimised by sending every $+$ term to $L$ and
every $-$ term to $U$, and maximised the other way round. This gives exactly the
two displayed inequalities.

For $(1)$: $p + q$ counts all subsets $A \subseteq F$, so $p + q = 2^{|F|}$. And

$$p - q \;=\; \sum_{A \subseteq F} (-1)^{|T|-|I|-|A|}
\;=\; (-1)^{|T|-|I|} \sum_{A \subseteq F} (-1)^{|A|}
\;=\; (-1)^{|T|-|I|}\,(1 - 1)^{|F|},$$

which is $(-1)^{|T|-|I|}$ when $|F| = 0$ and $0$ otherwise. $\blacksquare$

### Correspondence with the code

`sign_counts` returns `num_relevant` $= 2^{|F|}$ and `net_sign` exactly as in
$(1)$ (it forms $|T| - |I|$ as `targets @ (1 - included)` and zeroes the sign
unless $|F| = 0$), and `index_bounds` recovers

```python
p, q = (num_relevant + net_sign) / 2,  (num_relevant - net_sign) / 2
lower = weight * (p * value_lb - q * value_ub)   #  G (p L − q U)
upper = weight * (p * value_ub - q * value_lb)   #  G (p U − q L)
```

with `weight` $= G$ supplied by each index's `outside_weight` callback. This is
the boxed inequality verbatim.

> **Slack reading.** While any target feature is free ($|F| > 0$) we have
> $p = q = 2^{|F|-1}$, so the branch contributes only the slack
> $2^{|F|-1}G\,(L - U) \le 0$ to the lower bound and its mirror to the upper. The
> branch pins down a definite signed value only once all of $T$ is fixed
> ($|F| = 0$), where $p - q = (-1)^{|E|}$.

## Global soundness and convergence

1. **Partition.** The branch-and-bound leaves partition the $2^n$ coalitions:
   the root is the full lattice, and every split of a free feature divides a box
   into its exclude- and include-children (`split_coalitions`), which partition
   the parent. Each coalition lands in exactly one leaf.

2. **Sound enclosure.** By $(\ast)$, $\operatorname{index}(T)$ is the sum of the
   per-branch contributions $X$ over any such partition. Replacing each $X$ by
   the enclosure of the Proposition and summing yields a valid enclosure of
   $\operatorname{index}(T)$. The driver maintains this running sum incrementally
   (`lower ← lower − old + new` on each split), and a pruned branch keeps its
   current enclosure in the sum while being removed from further refinement —
   sound because the Proposition holds for any box, split or not.

3. **Convergence.** Splitting a free feature shrinks the value box monotonically.
   A fully split branch ($|F| = 0$ and no free outside features) is a single
   coalition whose value box is a point ($L = U$), so by the Proposition its
   contribution is computed *exactly*. Once every branch is fully split (or has
   tight value bounds) the global lower and upper bounds coincide with
   $\operatorname{index}(T)$.

## A recursive corollary (weight conservation)

The outside weight obeys a Pascal recursion that the closed forms inherit. When a
free outside feature is split, $f_o \to f_o - 1$, and the feature is excluded
($i_o \to i_o$) or included ($i_o \to i_o + 1$):

$$G(i_o, f_o) \;=\; \underbrace{G(i_o, f_o - 1)}_{\text{exclude child}}
\;+\; \underbrace{G(i_o + 1, f_o - 1)}_{\text{include child}} . \tag{2}$$

*Proof.* $G(i_o, f_o) = \sum_{b} \binom{f_o}{b} w_{\mathrm{out}}(i_o + b)$;
applying $\binom{f_o}{b} = \binom{f_o-1}{b} + \binom{f_o-1}{b-1}$ and reindexing
the second sum by $b' = b - 1$ gives the two child sums. $\blacksquare$

So the outside-weight mass is **conserved** across an outside split (the two
children's $G$ sum to the parent's), mirroring the $p+q = 2^{|F|}$ bookkeeping for
target splits. The driver recomputes $G$ from the closed form per box rather than
threading $(2)$ through the recursion, but $(2)$ is what makes that sound: the
sum of leaf contributions telescopes back to the index.
