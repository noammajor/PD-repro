"""Typed noise for the digress and switch arms: ConStruct's labels on our edge chain.

A molecule is edge existence plus labels: an element and a charge on every vertex, an order on
every bond. ConStruct keeps every vertex for the whole process and flips its labels with DiGress's
marginal transition; that part is used here unchanged (ConStruct's `MarginalTransition`, its
cosine schedule, its posterior). Edge existence is our `SwitchChain`, so the switch arm still
preserves the edge count and the diagram mask still acts on existence exactly as on unlabelled
graphs. The absorb arm needs none of this: ConStruct's `AbsorbingEdgesTransition` is already
typed, and model.py uses it directly.

Bond orders follow ConStruct's digress rule, not its absorb rule. Under absorbing noise every edge
still present is a real one, so ConStruct can fix an order when the edge appears. Switch and
digress noise also create fake edges, whose orders must stay correctable, which is why DiGress lets
orders flip. Concretely every pair carries a LATENT order, noised by the same marginal transition
whether or not the pair is an edge, and the model sees it only where the pair is present:

    model input E = [1 - present, present * order_onehot]          (none, order 1..O)

A clean non-edge's latent order is drawn from the order marginal (it is never scored), so the
latent process is a valid DiGress chain on every pair, and an edge that the reverse process creates
carries the latent order its posterior has been steering with the model's p(order | edge).
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from . import CONSTRUCT_ROOT  # noqa: F401  (sets sys.path)
from ConStruct import utils as cutils
from ConStruct.diffusion import diffusion_utils
from ConStruct.diffusion.noise_model import MarginalTransition

from .noise_switch import SwitchChain, pd_guide_posterior


# -- DiGress's own chain on typed graphs (noise=digress on a typed dataset) ------------------------
# The chain is ConStruct's MarginalTransition over the 1 + O bond classes, i.e. DiGress's marginal
# transition, driven through ConStruct's apply_noise / sample_limit_dist / sample_zs_from_zt_and_pred
# unmodified. The functions below are needed only for the diagram mask: they split ConStruct's
# reverse step into its probabilities and its draw, so the mask can act on P(bond) in between.
#
# Exactness. A draw of the 1 + O classes from prob_E is the same as drawing "bond" with
# P(bond) = 1 - prob_E[none] and then the order from prob_E[k] / sum_k prob_E[k]. digress_step
# rebuilds prob_E from those two factors, so with no change to P(bond) it is DiGress's step; the mask
# changes P(bond) exactly as it does on the switch arm and leaves P(order | bond) DiGress's.

def posterior_probs(chain, z_t: cutils.PlaceHolder, pred: cutils.PlaceHolder, s_int: torch.Tensor):
    """(prob_X, prob_E, prob_charges) of p(z_s | z_t): ConStruct's sample_zs_from_zt_and_pred line
    for line, stopped before its draw."""
    bs, n, _ = z_t.X.shape
    t_int = z_t.t_int
    Qtb = chain.get_Qt_bar(t_int=t_int)
    Qsb = chain.get_Qt_bar(t_int=s_int)
    Qt = chain.get_Qt(t_int)
    pred_X = F.softmax(pred.X, dim=-1)
    pred_E = F.softmax(pred.E, dim=-1)
    pred_charges = F.softmax(pred.charges, dim=-1)
    post = diffusion_utils.compute_batched_over0_posterior_distribution
    p_X = post(X_t=z_t.X, Qt=Qt.X, Qsb=Qsb.X, Qtb=Qtb.X)
    p_E = post(X_t=z_t.E, Qt=Qt.E, Qsb=Qsb.E, Qtb=Qtb.E)
    p_c = post(X_t=z_t.charges, Qt=Qt.charges, Qsb=Qsb.charges, Qtb=Qtb.charges)

    def normalise(u):
        u[torch.sum(u, dim=-1) == 0] = 1e-5
        return u / torch.sum(u, dim=-1, keepdim=True)

    prob_X = normalise((pred_X.unsqueeze(-1) * p_X).sum(dim=2))
    prob_c = normalise((pred_charges.unsqueeze(-1) * p_c).sum(dim=2))
    pred_E = pred_E.reshape((bs, -1, pred_E.shape[-1]))
    prob_E = normalise((pred_E.unsqueeze(-1) * p_E).sum(dim=-2)).reshape(bs, n, n, pred_E.shape[-1])
    return prob_X, prob_E, prob_c


def draw(chain, prob_X, prob_E, prob_c, z_t: cutils.PlaceHolder, s_int: torch.Tensor) -> cutils.PlaceHolder:
    """z_s from the probabilities: the rest of ConStruct's sample_zs_from_zt_and_pred."""
    bs, n, _ = z_t.X.shape
    node_mask = z_t.node_mask
    s = diffusion_utils.sample_discrete_features(prob_X, prob_E, prob_c, node_mask=node_mask)
    X_s = F.one_hot(s.X, num_classes=chain.X_classes).float()
    E_s = F.one_hot(s.E, num_classes=chain.E_classes).float()
    charges_s = (F.one_hot(s.charges, num_classes=chain.charges_classes).float() if prob_c.numel() > 0
                 else X_s.new_zeros((bs, n, 0)))
    return cutils.PlaceHolder(X=X_s, charges=charges_s, E=E_s,
                              y=torch.zeros(z_t.y.shape[0], 0, device=X_s.device),
                              t_int=s_int, t=s_int / chain.T, node_mask=node_mask).mask(node_mask)


def guide_post(post: torch.Tensor, present: torch.Tensor, node_mask: torch.Tensor, t_int: torch.Tensor,
               T: int, pd_guide: dict) -> torch.Tensor:
    """P(bond at s) after the diagram mask: SwitchChain.sample_zs's tilt and clamp. Both call
    noise_switch.pd_guide_posterior (this used to be a verbatim copy; since the removal-delta fix,
    pd_mask_rev 2, the code is shared so the two cannot drift; a test still checks they agree)."""
    return pd_guide_posterior(post, present, node_mask, t_int, T, pd_guide)


def digress_step(chain, z_t: cutils.PlaceHolder, pred: cutils.PlaceHolder, s_int: torch.Tensor,
                 pd_guide: dict | None = None) -> cutils.PlaceHolder:
    """One DiGress reverse step. Without a mask: ConStruct's sample_zs_from_zt_and_pred itself.
    With one: the same probabilities, the mask applied to P(bond), P(order | bond) kept."""
    if pd_guide is None:
        return chain.sample_zs_from_zt_and_pred(z_t, pred, s_int)
    prob_X, prob_E, prob_c = posterior_probs(chain, z_t, pred, s_int)
    present = z_t.E.argmax(-1) > 0
    p_bond = guide_post(1.0 - prob_E[..., 0], present, z_t.node_mask, z_t.t_int, chain.T, pd_guide)
    orders = prob_E[..., 1:]
    tot = orders.sum(-1, keepdim=True)
    # a pair the mask makes a bond where DiGress gave every order probability 0 (cannot happen with a
    # marginal transition, whose bond marginals are > 0, but kept safe): the order marginal
    marg = chain.E_marginals[1:].to(orders.device)
    orders = torch.where(tot > 0, orders / tot.clamp_min(1e-30), (marg / marg.sum()).expand_as(orders))
    prob_E = torch.cat([(1.0 - p_bond).unsqueeze(-1), p_bond.unsqueeze(-1) * orders], dim=-1)
    return draw(chain, prob_X, prob_E, prob_c, z_t, s_int)


def masked_bond_classes(cls_s: torch.Tensor, last_cls: torch.Tensor | None, present: torch.Tensor):
    """Bond classes of the absorb arm's graph after the construction mask (pd_mask_rev 2).

    cls_s   : (bs, n, n) long, the classes the chain drew at this step (0 = no bond), BEFORE the mask.
    last_cls: the memory returned by the previous call (None at the first step).
    present : (bs, n, n) bool, the masked graph (the construction state's adjacency).
    Returns (classes of the masked graph, updated memory).

    A pair outside the masked graph is 'none', whatever the chain drew. A pair inside it carries
    the class the chain sampled for it: at this step if it was proposed now, else at the step it
    was LAST proposed -- a proposal the mask deferred is drawn as 'none' again at later steps
    (it is absent from z_t), so without the memory an edge inserted from the pending list would
    enter the molecule with no bond class. Bonds already present never change class under
    absorbing noise, so remembering the latest nonzero draw is right for them too."""
    last_cls = cls_s if last_cls is None else torch.where(cls_s > 0, cls_s, last_cls)
    return torch.where(present, last_cls, torch.zeros_like(last_cls)), last_cls


def typed_E(present: torch.Tensor, order_oh: torch.Tensor) -> torch.Tensor:
    """(bs, n, n, 1 + O): class 0 'no bond' where absent, the latent order where present."""
    p = present.unsqueeze(-1)
    return torch.cat([1.0 - p, p * order_oh], dim=-1)


def _sym_categorical(probs: torch.Tensor, generator=None) -> torch.Tensor:
    """(bs, n, n) symmetric draw from (bs, n, n, K) probabilities (upper triangle mirrored)."""
    bs, n, _, K = probs.shape
    s = torch.multinomial(probs.reshape(-1, K), 1, generator=generator).reshape(bs, n, n)
    s = torch.triu(s, diagonal=1)
    return s + s.transpose(1, 2)


class TypedChain:
    """Existence by `edges` (a SwitchChain); element, charge and latent order by ConStruct.

    State: (present (bs, n, n) float {0,1}, labels PlaceHolder with X (bs, n, A), charges
    (bs, n, C) and E (bs, n, n, O) one-hot latent orders on every pair).
    """

    def __init__(self, edges: SwitchChain, T: int, atom_marginals, charge_marginals, order_marginals,
                 nu: float = 1.0):
        self.edges = edges
        self.T = int(T)
        ccfg = SimpleNamespace(model=SimpleNamespace(
            diffusion_steps=self.T, transition="marginal", nu={"x": 1.0, "c": 1.0, "e": float(nu), "y": 1.0}))
        self.labels = MarginalTransition(ccfg, x_marginals=torch.as_tensor(atom_marginals, dtype=torch.float),
                                         e_marginals=torch.as_tensor(order_marginals, dtype=torch.float),
                                         charges_marginals=torch.as_tensor(charge_marginals, dtype=torch.float),
                                         y_classes=0)
        self.n_atom = len(atom_marginals)
        self.n_charge = len(charge_marginals)                               # 0: no charges (DiGress)
        self.n_order = len(order_marginals)

    # passthroughs the model reads from the chain
    @property
    def last_fallbacks(self):
        return self.edges.last_fallbacks

    @property
    def last_pd_fallbacks(self):
        return getattr(self.edges, "last_pd_fallbacks", None)

    def clean_labels(self, X0: torch.Tensor, C0, B0: torch.Tensor, node_mask: torch.Tensor,
                     generator=None) -> cutils.PlaceHolder:
        """One-hot clean labels; non-edges get a latent order from the order marginal.
        C0 is None when charges are not modelled."""
        bs, n = X0.shape
        marg = self.labels.E_marginals.to(X0.device).expand(bs, n, n, -1)
        latent = _sym_categorical(marg, generator) + 1                      # 1..O
        order = torch.where(B0 > 0, B0, latent) - 1                         # 0..O-1
        z = cutils.PlaceHolder(X=F.one_hot(X0, self.n_atom).float(),
                               charges=(F.one_hot(C0, self.n_charge).float() if self.n_charge
                                        else X0.new_zeros((bs, n, 0)).float()),
                               E=F.one_hot(order, self.n_order).float(),
                               y=X0.new_zeros((bs, 0)).float(), node_mask=node_mask)
        return z.mask()

    def labels_at(self, z0: cutils.PlaceHolder, t_int: torch.Tensor) -> cutils.PlaceHolder:
        """ConStruct's apply_noise at a GIVEN t (its own draws t itself; ours shares t with the edges)."""
        Qtb = self.labels.get_Qt_bar(t_int=t_int)
        probX = z0.X @ Qtb.X
        probE = z0.E @ Qtb.E.unsqueeze(1)
        probC = z0.charges @ Qtb.charges if self.n_charge else z0.charges
        s = diffusion_utils.sample_discrete_features(probX=probX, probE=probE, prob_charges=probC,
                                                     node_mask=z0.node_mask)
        z = cutils.PlaceHolder(X=F.one_hot(s.X, self.n_atom).float(),
                               charges=(F.one_hot(s.charges, self.n_charge).float() if self.n_charge
                                        else z0.charges),
                               E=F.one_hot(s.E, self.n_order).float(), y=z0.y,
                               t_int=t_int, t=t_int.float() / self.T, node_mask=z0.node_mask)
        return z.mask()

    def forward_sample(self, present0, labels0, node_mask, t_int, cap=None):
        return (self.edges.forward_sample(present0, node_mask, t_int, cap=cap),
                self.labels_at(labels0, t_int))

    def sample_limit(self, node_mask, m, generator=None, cap=None):
        present = self.edges.sample_limit(node_mask, m, generator=generator, cap=cap)
        z = self.labels.sample_limit_dist(node_mask)
        return present, z

    def sample_zs(self, present_t, labels_t, out, t_int, s_int, m, node_mask, generator=None,
                  cap=None, pd_guide=None):
        """One reverse step. out: the denoiser's PlaceHolder (X, charges, E over 1 + O classes)."""
        lp = torch.logsumexp(out.E[..., 1:], dim=-1) - out.E[..., 0]
        present_s = self.edges.sample_zs(present_t, torch.sigmoid(lp), t_int, s_int, m, node_mask,
                                         generator=generator, cap=cap, pd_guide=pd_guide)
        labels_t.t_int = t_int
        pred = cutils.PlaceHolder(X=out.X, charges=out.charges, E=out.E[..., 1:],
                                  y=out.X.new_zeros((out.X.shape[0], 0)), node_mask=node_mask)
        labels_s = self.labels.sample_zs_from_zt_and_pred(labels_t, pred, s_int)
        return present_s, labels_s
