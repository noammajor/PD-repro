# PD-ConStruct: noising process, training loop, generation

As implemented in `pd_construct/`. Notation: a target graph G on n vertices with
m edges; its degree-filtration persistence diagram D = (P0, P1); vertices numbered by ascending
degree so that vertex v has target degree f(v) (the births of P0); M = n(n−1)/2 pairs; p = m/M.

## 1. Forward (noising) process: edge switching, count preserved

ConStruct's edge-absorbing schedule gives, for every step t = 1..T, a firing probability β_t and
the cumulative survival ᾱ_t = ∏_{s≤t}(1−β_s) (cosine schedule; ᾱ_0 = 1, ᾱ_T ≈ 0). ConStruct deletes
a fired edge; here it is moved, so the edge count never changes:

```
FORWARD(G, t):                                   # noise_switch.SwitchChain.forward_sample
    keep each edge of G independently with probability ᾱ_t
    k ← number of dropped edges
    insert k pairs drawn uniformly without replacement from the pairs not present after dropping
    return z_t                                   # exactly m edges, vertices fixed
```
The limit (t = T) is a uniform random graph with m edges. With the capacity projector the
k insertions are drawn only among pairs whose two endpoints still have spare capacity
(deg < f), one at a time, with a one-edge swap repair when no such pair exists; then
deg ≤ f holds at every t.

**Per-pair chain used for the reverse posterior.** The pairs are treated independently given m
(DiGress's factorised posterior); each pair follows ConStruct's marginal-transition form with the
graph's edge density as the marginal, π = (1−p, p):
```
Q_t     = (1−β′_t) I + β′_t 1πᵀ        present→absent β′_t(1−p),  absent→present β′_t p
Q̄_t     = ᾱ′_t I + (1−ᾱ′_t) 1πᵀ       stationary law π
```
ᾱ′_t is FORWARD's true survival of an original edge, not ConStruct's ᾱ_t: because a dropped edge
can be re-inserted, ᾱ′_t = ᾱ_t(1−p)/(1−ᾱ_t p) (mean field, exact to <0.002 for p ≤ 0.3), and
β′_t = 1 − ᾱ′_t/ᾱ′_{t−1} so that Q̄_{t−1}Q_t = Q̄_t exactly. With the capacity projector the
survival is measured instead (one pass over the training graphs for every 10th t, interpolated,
stored in the checkpoint), because the projected forward keeps more of the clean graph.

**The digress arm on molecules (QM9) is DiGress's chain, unmodified.** One marginal transition
over the five bond classes (none, single, double, triple, aromatic) and one over the elements,
Q̄_t = ᾱ_t I + (1−ᾱ_t) 1 mᵀ with the cosine schedule and T = 500, m the training marginals
pooled over every pair of every molecule, as DiGress counts them (QM9: bonds
[0.7261, 0.2383, 0.0274, 0.0082, 0], atoms C/N/O/F [0.7231, 0.1151, 0.1591, 0.0026] -- DiGress's
own constants). Forward, limit and reverse step are ConStruct's `MarginalTransition`
(`apply_noise`, `sample_limit_dist`, `sample_zs_from_zt_and_pred`). The diagram mask
(`noise_typed.digress_step`) acts on P(bond at s) = 1 − p_s(none) with the same tilt and clamp
as on the switch arm, and keeps DiGress's P(order | bond) = p_s(k) / Σ_k p_s(k); since a five-class
draw is exactly "bond?" then "which order?", the unmasked step is DiGress's. On unlabelled graphs
(comm20) the digress arm is the per-pair chain above with the count projection off, and with the
bare ᾱ_t in place of ᾱ′_t: its forward draws every pair independently and re-inserts nothing, so
the switching correction does not apply (samples drawn before `digress_posterior_rev` 2 used ᾱ′_t
in the reverse posterior all the same; `sample.py`).

## 2. Denoiser and conditioning

ConStruct's graph transformer predicts, for every pair, the probability that it is an edge of the
clean graph (two classes). Its input is the noisy graph z_t with ConStruct's structural and
spectral features, plus the diagram (`conditioning.PDConditioner`):

| where | feature |
|---|---|
| node v | one-hot f(v); (f(v) − deg_{z_t}(v)) / K; deg_{z_t}(v) / K |
| pair (u, v) | one-hot stage(u, v) = max(f(u), f(v)) |
| graph | for every stage k = 0..K: [m_k − used_k, comp_k − cc_k, cy_k − β1_k] / n; then m/M, n/n_max; and t/T |
| graph, `cond_pairing` | deaths[k, b] / n (which birth b dies at stage k: the pairing of P0) and its residual (alive_{z_t}[k, b] − alive[k, b]) / n, alive[k, b] = components born at b still alive after stage k |

The three per-stage counts alone do not determine D: they give the number of deaths at each stage
but not the births they pair with (QM9: 524 diagrams, 490 distinct conditionings). The
`cond_pairing` blocks (optional, `--cond-pairing`; run directories tagged `_pair`;
absent from checkpoints trained without it, which keep their input width) make the conditioning injective:
degrees + deaths matrix = P0, and P1 of a degree filtration is all essential, so cycles per stage = P1.

m_k (edges the diagram puts at stage k), cc_k (components alive at k) and cy_k (cycles born by k)
come from D; used_k, comp_k, β1_k are read off z_t's induced subgraph on {v : f(v) ≤ k}. The
residual block is zero exactly when z_t's per-stage counts match the target's.

## 3. Training loop

```
for each batch of training graphs (dense, schedule order, with f, deaths[k, b], cycles[k], m):
    t ~ Uniform{1..T}                                      # one t per graph
    z_t ← FORWARD(G, t)                                    # with cap = f if projector = capacity
    logits ← transformer(z_t, features(z_t), conditioning(z_t, D), t)      # (bs, n, n, 2)
    L_CE ← cross-entropy(logits, G) over the valid pairs   # ConStruct's loss, x0-parameterisation

    hard version:
        H ← prefix_state(G, n_keep ~ Uniform{0..m−1})      # a valid partial GFlowNet construction of G
        legal ← merge_mask(H) ∪ merge_mask(H)ᵀ ∪ cycle_mask(H)     # the GFlowNet's hard masks at H
        target ← legal ∩ (E(G) \ E(H))                     # the true next edges that are legal now
        L_legal ← logsumexp(ℓ[legal]) − logsumexp(ℓ[target])      # ℓ = present-logit = logits[..,1] − logits[..,0]
        loss ← L_CE + λ_mask · L_legal                     # λ_mask = 1

    soft version:
        Â ← sigmoid(ℓ), symmetrised                        # soft adjacency
        H ← (Â > 0.5); pair H's degree-filtration persistence exactly (which birth dies at which edge)
        values ← soft degrees d(v) = Σ_u Â[u,v]·H[u,v] at the paired vertices   # gradients flow here
        matching ← gudhi.wasserstein(order q=10, matching=True) on detached values
        B̂ ← max over matched pairs of the L∞ distance (soft); essentials matched by sorted births
        loss ← L_CE + γ · B̂                                # γ = 1

    AdamW (amsgrad), lr 2e-4; one rolling checkpoint every 10 epochs
```
The prefix state is built without copies: the GFlowNet's terminal labelling of G (edge codes
2·timestep + is_cycle), kept in (code, random) order for the first n_keep edges, quotas restored
by a union-find replay; it equals a `TopoEnv.step` replay exactly (tested). Every prefix has at
least one legal true next edge, so L_legal is always finite.

## 4. Generation

```
GENERATE(D):                                                # model.PDConstruct.sample
    n, m, f, stages, per-stage targets ← D
    z_T ← uniform graph with m edges                        # capacity-aware insertion if projector = capacity
    for t = T..1:
        p̂ ← sigmoid(ℓ(z_t))                                 # predicted clean-edge probabilities
        for each pair: P(present at t−1 | z_t, p̂) ∝ Σ_{x0} p̂(x0) Q_t[x_{t−1}, x_t] Q̄_{t−1}[x0, x_{t−1}] / Q̄_t[x0, x_t]
        z_{t−1} ← Bernoulli draws, then COUNT-PROJECT to exactly m edges
                   (remove excess ∝ 1−P, insert missing ∝ P; capacity-aware if projector = capacity)
    final = free:          return z_0                        # every sample returned, scored by bottleneck
    final = constructive:  return COMPLETE(D, proposal = p̂ at t = 1)
```
```
COMPLETE(D, proposal; temperature τ, backtracks B, property):   # pd_projector.complete
    s ← empty GFlowNet state for D's schedule
    repeat
        while quotas remain and a legal move exists:
            (type, u, v) ~ p ∝ (proposal[u,v] + ε)^{1/τ} over the legal merges and cycles
            if property given and adding (u,v) breaks it: block the pair, pick again
            s ← env.step(s, move)                            # quotas, timestep advance by the GFlowNet env
        if s.done: return adj(s), complete = True            # exactly compliant (M2: 66,000 cases, 0 failures)
        if backtracks = B: return adj(s), complete = False   # stuck
        undo every edge of the latest timestep (env.backward_step), backtracks += 1
```
COUNT-PROJECT: excess edges removed with Gumbel-top-k keys log(1−P+ε)+g, missing ones inserted
with keys log(P+ε)+g, i.e. sampling without replacement proportional to the weights; with the
capacity projector, over-capacity vertices are relieved first and insertions respect spare
capacity (swap repair when none is feasible; fallbacks counted).

Evaluation (`evaluate.py`): per attempt, exact equality of degPD(sample) with D (`is_compliant`);
distinct graphs per PD (WL hash + isomorphism); exact bottleneck to D for every sample (∞ when the
component count differs); PDs covered; planar share; degree-sequence match.
