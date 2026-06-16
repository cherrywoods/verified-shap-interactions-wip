# Proofs: interaction-index coalition weights

Correctness proofs for the coalition-weight computations behind the certified
interaction-index bounds. Every implemented index is a sum over all coalitions
whose weight factorises into a Möbius sign over the target's features times a
nonnegative *outside weight* over the rest; the branch-and-bound driver bounds it
by partitioning the coalition lattice. The shared structure is proved once; each
index note proves only its own outside weight.

| Note | Index | Outside weight `G` (branch with `i_o` included, `f_o` free outside features) |
|------|-------|------------------------------------------------------------------------------|
| [`interaction_bab.md`](interaction_bab.md) | shared driver | per-branch bound `G(pL − qU) ≤ X ≤ G(pU − qL)`; global soundness + convergence |
| [`moebius.md`](moebius.md) | Möbius transform `m(T)` | `[i_o = 0]` |
| [`sii.md`](sii.md) | Shapley interaction index `SII(T)` | `i_o! (m − i_o − f_o)! / (m − f_o + 1)!`, `m = n − |T|` |
| [`stii.md`](stii.md) | Shapley–Taylor index `STII(T)`, order `k` | `[i_o = 0]` if `|T| < k`; `k · i_o! (n − 1 − i_o − f_o)! / (n − f_o)!` if `|T| = k` |

Read [`interaction_bab.md`](interaction_bab.md) first: it proves the per-branch
bound and the global soundness/convergence argument that the three index notes
rely on. Each index note then derives (i) the index's all-coalitions reweighting
and (ii) the closed form of its outside weight `G`, and points back to the code.

The Banzhaf value — a *semivalue*, not an interaction index — is proved
separately in `docs/banzhaf_weights.md` (on the `banzaf` branch).

Faith-Shap is not yet implemented and has no proof here.

All closed forms and reweightings in these notes were checked numerically against
brute-force evaluation of the index definitions.
