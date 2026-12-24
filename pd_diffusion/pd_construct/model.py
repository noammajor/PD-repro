"""PD-conditioned ConStruct denoiser with edge-switching noise.

ConStruct's graph transformer and extra features are used as a library; the noise is
SwitchChain (noise_switch.py), the conditioning PDConditioner (conditioning.py), the losses
losses.py, and version 1's constructive final step pd_projector.py.

    version = "hard"   loss = CE + lambda_mask * L_legal;   sampling ends in the PD projector
    version = "soft"   loss = CE + gamma * B_hat;            sampling returns the free final graph
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F

from . import CONSTRUCT_ROOT  # noqa: F401  (sets sys.path)
from ConStruct import utils as cutils
from ConStruct.diffusion.extra_features import ExtraFeatures
from ConStruct.diffusion.extra_features_molecular import ExtraMolecularFeatures
from ConStruct.models.transformer_model import GraphTransformer
from ConStruct.diffusion.noise_model import AbsorbingEdgesTransition, MarginalTransition

from . import pd_projector
from .conditioning import PDConditioner, cond_pairing_of, pd_targets
from .data import GraphItem, collate
from .losses import bottleneck_loss_batch, masked_legal_move_loss, pdm_loss_batch
from .balance import GradBalancer, LossBalancer
from .noise_switch import SwitchChain, cosine_beta_schedule_discrete, valid_pair_mask
from .noise_typed import TypedChain, digress_step, masked_bond_classes, typed_E

# DiGress's lambda_train [E, y] = [5, 0] with X at 1 (its qm9_no_h.yaml and model/discrete.yaml).
# DiGress models no charges; the charge weight 2 is ConStruct's and applies only to a dataset
# prepared with --charges.
LAMBDA_TYPED = (1.0, 2.0, 5.0)


def _ns(d):
    """dict -> nested SimpleNamespace (ConStruct's ExtraFeatures reads cfg.model.*)."""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in d.items()})
    return d


class PDConstruct(pl.LightningModule):
    def __init__(self, cfg: dict, stats: dict):
        """cfg: see train.py (model / train / loss sections); stats: DatasetStats fields."""
        super().__init__()
        self.save_hyperparameters()
        self.cfg = _ns(cfg)
        self.stats = _ns(stats)
        self.T = int(self.cfg.model.diffusion_steps)
        self.version = self.cfg.model.version
        assert self.version in ("hard", "soft")
        self.projector = getattr(self.cfg.model, "projector", "none")      # none | capacity
        assert self.projector in ("none", "capacity")
        K_max, n_max = int(self.stats.K_max), int(self.stats.max_n_nodes)
        # cond_pairing: the diagram's birth-death pairing (deaths[k, b]) and its residual in the
        # global feature, which makes the conditioning injective on diagrams (conditioning.py).
        # It widens y, so a cfg WITHOUT the key -- every checkpoint trained before it existed,
        # rebuilt from its own hyperparameters by load_from_checkpoint -- means False and gets the
        # dimensions it was trained with. default_cfg sets it True for new runs.
        self.cond_pairing = cond_pairing_of(self.cfg)
        self.conditioner = PDConditioner(K_max, n_max, pairing=self.cond_pairing)
        # Typed datasets (molecules): ConStruct's encoding -- an element and a charge per vertex, a
        # bond class per pair (0 = none, 1..O = order). Untyped datasets keep X=1, E=2 exactly.
        am = getattr(self.stats, "atom_marginals", None)
        self.typed = am is not None
        if self.typed:
            cm = getattr(self.stats, "charge_marginals", None)
            self.dX, self.dC = len(am), (0 if cm is None else len(cm))      # dC 0: DiGress, no charges
            self.dE = 1 + len(self.stats.order_marginals)
        else:
            self.dX, self.dC, self.dE = 1, 0, 2
        self.noise = getattr(self.cfg.model, "noise", "switch")   # switch (ours) | construct (ConStruct) | digress (DiGress)
        assert self.noise in ("switch", "construct", "digress", "degswap")
        # a ConStruct noise model (one categorical state per pair, driven through its API): the
        # absorb arm always, and DiGress's marginal transition for digress on typed data
        self.categorical = self.noise == "construct" or (self.noise == "digress" and self.typed)
        if self.noise == "construct":
            # ConStruct's own edge-absorbing chain, unmodified: edges are deleted on the way in and
            # created on the way out, the edge count is free, and there is no count projection.
            nu = float(self.cfg.model.nu_e)
            # built by hand, not through _ns(): ConStruct indexes cfg.model.nu as a dict (nu[m]),
            # and _ns would turn it into a namespace
            ccfg = SimpleNamespace(model=SimpleNamespace(
                diffusion_steps=self.T, transition="absorbing_edges",
                nu={"x": 1.0, "c": 1.0, "e": nu, "y": 1.0}))
            p = float(getattr(self.stats, "edge_marginal", 0.1))
            if self.typed:
                # ConStruct's own typed chain: labels flip by the marginal, bonds are absorbed
                order = torch.tensor(self.stats.order_marginals, dtype=torch.float)
                self.chain = AbsorbingEdgesTransition(
                    ccfg, x_marginals=torch.tensor(self.stats.atom_marginals, dtype=torch.float),
                    e_marginals=torch.cat([torch.tensor([1.0 - p]), p * order]),
                    charges_marginals=self._charge_marginals(), y_classes=0)
            else:
                self.chain = AbsorbingEdgesTransition(ccfg, x_marginals=torch.ones(1),
                                                      e_marginals=torch.tensor([1.0 - p, p]),
                                                      charges_marginals=torch.zeros(0), y_classes=0)
            assert self.projector == "none", "the capacity projector needs a count-preserving chain"
        elif self.noise == "degswap":
            # degree-preserving double-edge swaps (noise_degswap): every vertex keeps its degree at
            # every step of both processes, so neither projector applies; structure-only for now
            assert not self.typed, "degswap is not implemented for typed datasets (bond orders)"
            assert self.projector == "none", "degswap keeps degrees exact; the capacity projector is moot"
            from .noise_degswap import DegSwapChain
            self.chain = DegSwapChain(cosine_beta_schedule_discrete(self.T, self.cfg.model.nu_e),
                                      acceptance=float(getattr(self.stats, "swap_acceptance", 1.0)),
                                      tau=float(getattr(self.cfg.model, "swap_tau", 1.0)),
                                      n_cand=int(getattr(self.cfg.model, "swap_candidates", 16)))
        elif self.noise == "digress" and self.typed:
            # DiGress's own chain on molecules, unmodified: ONE marginal transition over the 1 + O
            # bond classes (none, single, double, triple, aromatic) and one over the elements, with
            # DiGress's marginals -- the bond-class marginal pooled over every pair of every
            # training molecule, as DiGress's edge_counts counts it. Driven through ConStruct's
            # apply_noise / sample_limit_dist / sample_zs_from_zt_and_pred exactly as the absorb arm
            # is; the diagram mask is noise_typed.digress_step. (Untyped digress, comm20, keeps the
            # SwitchChain branch below.)
            p = getattr(self.stats, "edge_marginal_pooled", None)
            assert p is not None, "typed digress needs stats.edge_marginal_pooled (train.py writes it)"
            ccfg = SimpleNamespace(model=SimpleNamespace(
                diffusion_steps=self.T, transition="marginal",
                nu={"x": 1.0, "c": 1.0, "e": float(self.cfg.model.nu_e), "y": 1.0}))
            order = torch.tensor(self.stats.order_marginals, dtype=torch.float)
            self.chain = MarginalTransition(
                ccfg, x_marginals=torch.tensor(self.stats.atom_marginals, dtype=torch.float),
                e_marginals=torch.cat([torch.tensor([1.0 - float(p)]), float(p) * order]),
                charges_marginals=self._charge_marginals(), y_classes=0)
            assert self.projector == "none", "the capacity projector needs a count-preserving chain"
        else:
            # digress is the same per-pair chain with the count projection switched off, so
            # the only difference from switching is whether the edge total is held fixed
            self.chain = SwitchChain(cosine_beta_schedule_discrete(self.T, self.cfg.model.nu_e),
                                     locality=getattr(self.cfg.model, "locality", 0.0),
                                     preserve_count=(self.noise != "digress"))
            if getattr(self.stats, "survival_table", None) is not None:  # measured at train start (train.py)
                self.chain.set_survival_table(self.stats.survival_table)
            if self.typed:
                # existence stays this chain; ConStruct's marginal transition carries the labels
                self.chain = TypedChain(self.chain, self.T, self.stats.atom_marginals,
                                        self._charge_marginals(), self.stats.order_marginals,
                                        nu=float(self.cfg.model.nu_e))

        # ConStruct's extra features need an object with max_n_nodes; dims as in its __init__
        self.extra_features = ExtraFeatures(cfg=self.cfg, dataset_infos=SimpleNamespace(max_n_nodes=n_max))
        in_dims = cutils.PlaceHolder(X=self.dX, charges=self.dC, E=self.dE, y=0)
        in_dims = self.extra_features.update_input_dims(in_dims)
        # DiGress's domain features for molecules (its main.py: ExtraMolecularFeatures for QM9):
        # estimated charge and current valency per atom, molecular weight. ConStruct's copy of
        # DiGress's class, fed DiGress's QM9 dataset_infos from types.json via train.py.
        mi = getattr(self.stats, "mol_info", None) if self.typed else None
        self.domain_features = None
        if mi is not None:
            self.domain_features = ExtraMolecularFeatures(SimpleNamespace(
                remove_h=bool(mi.remove_h), valencies=list(mi.valencies),
                atom_weights=list(mi.atom_weights), max_weight=float(mi.max_weight)))
            in_dims = self.domain_features.update_input_dims(in_dims)
        cd = self.conditioner.dims
        in_dims.X += cd["X"]
        in_dims.E += cd["E"]
        in_dims.y += cd["y"] + 1                                  # + t, hstacked as ConStruct does
        out_dims = cutils.PlaceHolder(X=self.dX, charges=self.dC, E=self.dE, y=0)
        # The guidance axis of the grid. "tam" swaps the denoiser for TAGG's TAM transformer,
        # fed with OUR diagram conditioning in place of their persistence landscape, so conditioning
        # is identical across every cell and only the architecture differs.
        self.guidance = getattr(self.cfg.model, "guidance", "none")
        if self.guidance == "tam":
            from . import tam_backbone
            # TAGG's transformer has no charges slot: they ride in X on the way in and out
            tin = cutils.PlaceHolder(X=in_dims.X + in_dims.charges, charges=0, E=in_dims.E, y=in_dims.y)
            tout = cutils.PlaceHolder(X=out_dims.X + out_dims.charges, charges=0, E=out_dims.E, y=out_dims.y)
            self.model = tam_backbone.build(self.cfg, tin, tout, dv=cd["y"] + 1)
        else:
            self.model = GraphTransformer(input_dims=in_dims, n_layers=self.cfg.model.n_layers,
                                      hidden_mlp_dims=vars(self.cfg.model.hidden_mlp_dims),
                                          hidden_dims=vars(self.cfg.model.hidden_dims), output_dims=out_dims,
                                          dropout=self.cfg.model.dropout,
                                          dropout_in_and_out=self.cfg.model.dropout_in_and_out)
        self.rng = np.random.default_rng(int(self.cfg.train.seed))
        self._epoch_t0 = None
        # With balancing on, gamma/lambda are weights RELATIVE to CE, so the loss axis of the
        # grid compares mechanisms instead of scales. Off by default: every existing config then
        # trains exactly as before (see balance.py for the measured magnitudes that motivate it).
        bal = float(getattr(self.cfg.loss, "balance", 0.0) or 0.0)
        # "value" matches each term's magnitude to CE, which is what the 27-cell comm20 grid
        # ran and is kept so those runs reproduce. It turned out to equalise the wrong quantity --
        # bottleneck came out inert and pdm destructive at near-identical weights -- so "grad"
        # matches gradient norms at the shared logits instead, and is the mode to use. See
        # balance.py for the measurements.
        self.balance_mode = str(getattr(self.cfg.loss, "balance_mode", "value") or "value")
        if bal <= 0:
            self.balancer = None
        elif self.balance_mode == "grad":
            # balance_clip (balance.py, revision 2): bounds what one batch can do to the running
            # ratio. Absent from a cfg written before it existed -> 0 = off, as that cfg ran.
            self.balancer = GradBalancer(beta=bal, clip=float(getattr(self.cfg.loss, "balance_clip", 0.0) or 0.0))
        else:
            self.balancer = LossBalancer(beta=bal)

    # -- denoiser ------------------------------------------------------------


    # -- ConStruct chain plumbing ------------------------------------

    def _placeholder(self, E, node_mask, t_int=None):
        """Our (bs, n, n) binary E as the PlaceHolder ConStruct's noise model expects."""
        bs, n, _ = E.shape
        dev = E.device
        z = cutils.PlaceHolder(X=torch.ones(bs, n, 1, device=dev),
                               charges=E.new_zeros((bs, n, 0)),
                               E=F.one_hot((E > 0).long(), 2).float(),
                               y=E.new_zeros((bs, 0)),
                               node_mask=node_mask)
        if t_int is not None:
            z.t_int, z.t = t_int, t_int.float() / self.T
        return z.mask()

    def _forward_noise(self, E0, node_mask, t_int, cap=None):
        """z_t for either chain. The ConStruct chain draws its own t, so it is returned too."""
        if self.noise in ("switch", "digress", "degswap"):
            return self.chain.forward_sample(E0, node_mask, t_int, cap=cap), t_int
        z_t = self.chain.apply_noise(self._placeholder(E0, node_mask))
        return z_t.E.argmax(-1).float(), z_t.t_int

    def logits(self, E_t, node_mask, f, deaths, cycles, t_int, labels=None, return_out=False):
        """(bs, n, n, 2) class logits of the clean graph per pair and (bs, n, n) present-logit.

        Typed: pass the labels of the noisy state (TypedChain labels, or ConStruct's typed z_t for
        the absorb arm); E_logits is then (bs, n, n, 1 + O) and the present-logit is
        logsumexp(orders) - none, i.e. log p(edge) - log p(no edge). return_out adds the denoiser's
        output (X / charges logits)."""
        if labels is not None:
            return self._logits_typed(E_t, node_mask, f, deaths, cycles, t_int, labels, return_out)
        bs, n, _ = E_t.shape
        E_oh = F.one_hot((E_t > 0).long(), 2).float()
        z = cutils.PlaceHolder(X=torch.ones(bs, n, 1, device=E_t.device), charges=E_t.new_zeros((bs, n, 0)),
                               E=E_oh, y=E_t.new_zeros((bs, 0)), t_int=t_int, t=t_int.float() / self.T,
                               node_mask=node_mask).mask()
        extra = self.extra_features(z)
        cX, cE, cy = self.conditioner(E_t, node_mask, f, deaths, cycles)
        inp = z.copy()
        inp.X = torch.cat((z.X, extra.X, cX), dim=2).float()
        inp.E = torch.cat((z.E, extra.E, cE), dim=3).float()
        inp.y = torch.hstack((z.y, extra.y, cy, z.t)).float()
        if self.guidance == "tam":
            mu = torch.hstack((cy, z.t)).float()        # the same vector that feeds inp.y
            out = self.model(inp.X, inp.E, inp.y, node_mask, mu)
        else:
            out = self.model(inp)
        E_logits = out.E                                           # (bs, n, n, 2), symmetric, zero diag
        if return_out:
            return E_logits, E_logits[..., 1] - E_logits[..., 0], out
        return E_logits, E_logits[..., 1] - E_logits[..., 0]

    def _logits_typed(self, E_t, node_mask, f, deaths, cycles, t_int, labels, return_out):
        bs, n, _ = E_t.shape
        E_in = labels.E if labels.E.shape[-1] == self.dE else typed_E(E_t, labels.E)
        z = cutils.PlaceHolder(X=labels.X.float(), charges=labels.charges.float(), E=E_in.float(),
                               y=E_t.new_zeros((bs, 0)), t_int=t_int, t=t_int.float() / self.T,
                               node_mask=node_mask).mask()
        extra = self.extra_features(z)
        cX, cE, cy = self.conditioner(E_t, node_mask, f, deaths, cycles)
        inp = z.copy()
        # ConStruct's / DiGress's order (diffusion_model_discrete.forward): X, charges, the extra
        # features, the domain (molecular) features; then our diagram conditioning
        dom = [self.domain_features(z)] if self.domain_features is not None else []
        inp.X = torch.cat([z.X, z.charges, extra.X] + [d.X.float() for d in dom] + [cX], dim=2).float()
        inp.E = torch.cat([z.E, extra.E] + [d.E for d in dom] + [cE], dim=3).float()
        inp.y = torch.hstack([z.y, extra.y] + [d.y.float() for d in dom] + [cy, z.t]).float()
        if self.guidance == "tam":
            mu = torch.hstack((cy, z.t)).float()
            o = self.model(inp.X, inp.E, inp.y, node_mask, mu)
            out = SimpleNamespace(X=o.X[..., :self.dX], charges=o.X[..., self.dX:self.dX + self.dC],
                                  E=o.E, y=o.y)
        else:
            out = self.model(inp)
        E_logits = out.E                                           # (bs, n, n, 1 + O)
        lp = torch.logsumexp(E_logits[..., 1:], dim=-1) - E_logits[..., 0]
        if return_out:
            return E_logits, lp, out
        return E_logits, lp

    def _charge_marginals(self):
        cm = getattr(self.stats, "charge_marginals", None)
        return torch.zeros(0) if cm is None else torch.tensor(cm, dtype=torch.float)

    def ce_typed(self, out, E_logits, X0, C0, B0, node_mask):
        """DiGress's TrainLoss: lambda_X CE(elements) + lambda_E CE(bond class), plus lambda_C
        CE(charges) when charges are modelled (ConStruct's TrainLoss)."""
        pairs = valid_pair_mask(node_mask)
        cx = F.cross_entropy(out.X[node_mask], X0[node_mask])
        cc = (F.cross_entropy(out.charges[node_mask], C0[node_mask]) if self.dC
              else out.X.new_zeros(()))
        ce = F.cross_entropy(E_logits[pairs], B0[pairs])
        lx, lc, le = LAMBDA_TYPED
        return lx * cx + lc * cc + le * ce, (cx, cc, ce)

    def _typed_clean(self, X0, C0, B0, node_mask):
        """ConStruct's one-hot clean molecule (absorb arm)."""
        ch = F.one_hot(C0, self.dC).float() if self.dC else X0.new_zeros((*X0.shape, 0)).float()
        z = cutils.PlaceHolder(X=F.one_hot(X0, self.dX).float(), charges=ch,
                               E=F.one_hot(B0, self.dE).float(), y=X0.new_zeros((X0.shape[0], 0)).float(),
                               node_mask=node_mask)
        return z.mask()

    def ce_loss(self, E_logits, E0, node_mask):
        pairs = valid_pair_mask(node_mask)
        return F.cross_entropy(E_logits[pairs], (E0[pairs] > 0).long())

    def step_losses(self, batch, log_prefix):
        E0, mask = batch["E"].to(self.device), batch["node_mask"].to(self.device)
        f, deaths, cycles = (batch[k].to(self.device) for k in ("f", "deaths", "cycles"))
        bs = E0.shape[0]
        t_int = torch.randint(1, self.T + 1, (bs, 1), device=self.device)
        cap = f if self.projector == "capacity" else None
        if self.typed:
            X0, B0 = batch["X"].to(self.device), batch["B"].to(self.device)
            C0 = batch["C"].to(self.device) if self.dC else None
            if self.categorical:
                labels = self.chain.apply_noise(self._typed_clean(X0, C0, B0, mask))
                t_int = labels.t_int
                E_t = (labels.E.argmax(-1) > 0).float()
            else:
                labels0 = self.chain.clean_labels(X0, C0, B0, mask)
                E_t, labels = self.chain.forward_sample(E0, labels0, mask, t_int, cap=cap)
            E_logits, lp, out = self.logits(E_t, mask, f, deaths, cycles, t_int, labels=labels,
                                            return_out=True)
            ce, (cx, cc, ceE) = self.ce_typed(out, E_logits, X0, C0, B0, mask)
            logs = {f"{log_prefix}/ce": ce.detach(), f"{log_prefix}/ce_atom": cx.detach(),
                    f"{log_prefix}/ce_bond": ceE.detach()}
            if self.dC:
                logs[f"{log_prefix}/ce_charge"] = cc.detach()
        else:
            E_t, t_int = self._forward_noise(E0, mask, t_int, cap=cap)
            E_logits, lp = self.logits(E_t, mask, f, deaths, cycles, t_int)
            ce = self.ce_loss(E_logits, E0, mask)
            logs = {f"{log_prefix}/ce": ce.detach()}
        if cap is not None:
            logs[f"{log_prefix}/capacity_fallbacks"] = self.chain.last_fallbacks.float().mean()
        loss = ce

        def _w(name, term):
            """The term as it enters the loss: itself, or rescaled to CE when balancing is on.

            E_logits is the tensor CE and every compliance term are both functions of, so it is
            where the gradient mode measures their relative strength.
            """
            if self.balancer is None:
                return term
            out = self.balancer(name, term, ce, E_logits)
            logs[f"{log_prefix}/{name}_scale"] = torch.tensor(self.balancer.scale_of(name) or 0.0)
            nn = getattr(self.balancer, "norms_of", lambda _n: None)(name)
            # the norms are measured in training only (validation has no gradient and leaves the
            # balancer untouched), so under no_grad they would be the last TRAINING batch's
            if nn is not None and torch.is_grad_enabled():
                # the two numbers that decide whether this term is doing anything at all
                logs[f"{log_prefix}/gnorm_ce"] = torch.tensor(nn[0] or 0.0)
                logs[f"{log_prefix}/gnorm_{name}"] = torch.tensor(nn[1] or 0.0)
            return out

        if self.version == "hard" and self.cfg.loss.lambda_mask > 0:
            lm, bad = masked_legal_move_loss(lp, batch["items"], self.rng)
            loss = loss + self.cfg.loss.lambda_mask * _w("legal_move", lm)
            logs[f"{log_prefix}/legal_move"] = lm.detach()
            logs[f"{log_prefix}/legal_move_no_target"] = torch.tensor(float(bad))
        if self.version == "soft" and self.cfg.loss.gamma > 0:
            bl, vals = bottleneck_loss_batch(torch.sigmoid(lp), mask, batch["items"], q=self.cfg.loss.q,
                                             K_max=float(self.stats.K_max))
            loss = loss + self.cfg.loss.gamma * _w("bottleneck", bl)
            logs[f"{log_prefix}/bottleneck"] = bl.detach()
        # TAGG's PDM loss as a third compliance term, selected by compliance_loss="pdm".
        # Imported from their tree, never reimplemented, so this column is comparable to theirs.
        if getattr(self.cfg.loss, "compliance_loss", "") == "pdm":
            pl, n_scored = pdm_loss_batch(E0, torch.sigmoid(lp), mask)
            loss = loss + self.cfg.loss.gamma_pdm * _w("pdm", pl)
            logs[f"{log_prefix}/pdm"] = pl.detach() if torch.is_tensor(pl) else torch.tensor(float(pl))
            logs[f"{log_prefix}/pdm_scored"] = torch.tensor(float(n_scored))
        logs[f"{log_prefix}/loss"] = loss.detach()
        return loss, logs

    def training_step(self, batch, i):
        loss, logs = self.step_losses(batch, "train")
        self.log_dict(logs, batch_size=batch["E"].shape[0], on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, i):
        loss, logs = self.step_losses(batch, "val")
        self.log_dict(logs, batch_size=batch["E"].shape[0], on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def on_train_epoch_start(self):
        self._epoch_t0 = time.time()

    def on_train_epoch_end(self):
        m = self.trainer.callback_metrics
        parts = " ".join(f"{k.split('/')[1]} {float(v):.4f}" for k, v in m.items() if k.startswith("train/"))
        dt = time.time() - (self._epoch_t0 or time.time())
        print(f"epoch {self.current_epoch + 1}: {parts} | {dt:.1f}s", flush=True)

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.cfg.train.lr, amsgrad=True,
                                 weight_decay=self.cfg.train.weight_decay)

    # -- balancer state in the checkpoint (balance.py, revision 2) -----------
    # The running scales are plain Python state, not parameters or buffers, so they are carried in
    # the checkpoint dict by these two Lightning hooks rather than in state_dict: a state_dict key
    # would make every checkpoint written before this fail the strict load. Lightning calls
    # on_load_checkpoint both when Trainer.fit resumes (ckpt_path) and in load_from_checkpoint.

    BALANCER_CKPT_KEY = "pdc_balancer"

    def on_save_checkpoint(self, checkpoint):
        if self.balancer is not None:
            checkpoint[self.BALANCER_CKPT_KEY] = self.balancer.state_dict()

    def on_load_checkpoint(self, checkpoint):
        if self.balancer is None:
            return
        if self.balancer.load_state_dict(checkpoint.get(self.BALANCER_CKPT_KEY)):
            print(f"[balance] restored the running scales: {self.balancer.state_dict()['scale']}", flush=True)
        else:
            # written before revision 2 (no entry), or by the other balance mode: start fresh, as
            # every restart did until now
            print("[balance] the checkpoint carries no usable balancer state; the running scales "
                  "start from the next training batch", flush=True)

    # -- generation ---------------------------------------------------

    @torch.no_grad()
    def sample(self, items: list, n_samples: int, batch_size: int = 64, temperature: float = 1.0,
               k_max: int = 1, backtrack: int = 0, property: str | None = None, seed: int = 0,
               progress: bool = False, final: str = "auto", pd_mask: bool = False,
               pd_mask_cycles: bool = True, pd_mask_strength: float = 2.0,
               pd_mask_anneal: bool = True, pd_mask_hard: bool = False, pd_mask_continue: bool = False) -> list:
        """n_samples graphs per target PD. Returns, per item, a list of dicts {adj (schedule
        order, bool), complete, edges_placed, attempts}.
        final: "constructive" runs the masked constructive final step (with backtracking and
        the property filter) on the chain's last prediction; "free" returns the chain's last graph
        with complete=True; "auto" = constructive for the hard version, free for the soft one. The
        versions differ in their training loss only, so either checkpoint can use either ending."""
        if final == "auto":
            final = "constructive" if self.version == "hard" else "free"
        assert final in ("constructive", "free")
        self.eval()
        g = torch.Generator(device=self.device).manual_seed(seed)
        rng = np.random.default_rng(seed)
        reps = [it for it in items for _ in range(n_samples)]
        out = [[] for _ in items]
        K_max = int(self.stats.K_max)
        for start in range(0, len(reps), batch_size):
            chunk = reps[start:start + batch_size]
            b = collate(chunk, K_max)
            mask = b["node_mask"].to(self.device)
            f, deaths, cycles, m = (b[k].to(self.device) for k in ("f", "deaths", "cycles", "m"))
            bs = mask.shape[0]
            cap = f if self.projector == "capacity" else None
            guide = None
            if pd_mask and self.noise in ("switch", "digress", "degswap"):
                # Restrict each reverse step to moves that do not increase the distance to
                # the target diagram (degrees, per-stage edge counts, total cycles)
                m_k, _cc_k, cy_k = pd_targets(f, mask, deaths, cycles)
                guide = {"f": f, "m_k": m_k, "beta1": cy_k[:, -1], "cycles": pd_mask_cycles,
                         "strength": pd_mask_strength, "anneal": pd_mask_anneal,
                         "hard": pd_mask_hard}
            pd_fb = torch.zeros(bs, dtype=torch.long, device=self.device)
            # Absorbing denoising is monotone (ConStruct asserts no edge is ever removed in
            # the reverse), so each state is a growing subgraph of the empty graph -- a genuine
            # partial construction. That lets the real mask run INSIDE denoising here, which is
            # impossible under switching. One env + state per row, advanced as edges are accepted.
            envs = states = None
            if pd_mask and self.noise == "construct":
                envs = [pd_projector.TopoEnv(it.sched) for it in chunk]
                states = [e.new() for e in envs]
                rejected_ct = [0] * len(chunk)
                # pd_mask_rev 2: proposals the mask DEFERRED, per row. The construction is
                # stage-ordered, so most rejected insertions are merely early (their stage is not
                # open yet); they are retried as the state advances instead of being forgotten.
                # A deferred pair is not in E_t: the denoiser sees the masked graph only.
                pending = [[] for _ in chunk]
                last_cls = None                     # typed: the bond class last sampled per pair
            labels = None                                               # typed datasets only
            if self.categorical:
                # absorb: the empty graph; digress: DiGress's limit (marginals), no m constraint
                z = self.chain.sample_limit_dist(mask)
                if self.typed:
                    labels, E_t = z, (z.E.argmax(-1) > 0).float()
                else:
                    E_t = z.E.argmax(-1).float()
            elif self.noise == "degswap":
                E_t = self.chain.sample_limit(mask, m, generator=g, f=f)   # z_T on the target degrees
            elif self.typed:
                E_t, labels = self.chain.sample_limit(mask, m, generator=g, cap=cap)
            else:
                E_t = self.chain.sample_limit(mask, m, generator=g, cap=cap)
            pred = None
            fallbacks = torch.zeros(bs, dtype=torch.long, device=self.device)
            if cap is not None:
                fallbacks += self.chain.last_fallbacks
            for s in reversed(range(0, self.T)):
                t_int = torch.full((bs, 1), s + 1, device=self.device, dtype=torch.long)
                if self.typed:
                    E_logits, lp, out_t = self.logits(E_t, mask, f, deaths, cycles, t_int, labels=labels,
                                                      return_out=True)
                else:
                    E_logits, lp = self.logits(E_t, mask, f, deaths, cycles, t_int)
                pred = torch.sigmoid(lp)
                s_int = torch.full((bs, 1), s, device=self.device, dtype=torch.long)
                if self.categorical:
                    if self.typed:
                        labels.t_int, labels.t = t_int, t_int.float() / self.T
                        z_t = labels
                        p_hat = cutils.PlaceHolder(X=out_t.X, charges=out_t.charges, E=E_logits,
                                                   y=E_t.new_zeros((bs, 0)), node_mask=mask)
                    else:
                        z_t = self._placeholder(E_t, mask, t_int)
                        p_hat = cutils.PlaceHolder(X=torch.zeros(bs, mask.shape[1], 1, device=self.device),
                                                   charges=E_t.new_zeros((bs, mask.shape[1], 0)),
                                                   E=E_logits, y=E_t.new_zeros((bs, 0)), node_mask=mask)
                    E_prev = E_t
                    if self.noise == "digress":
                        # DiGress's step; with the diagram mask, the mask acts on P(bond) only
                        z_s = digress_step(self.chain, z_t, p_hat, s_int, pd_guide=guide)
                    else:
                        z_s = self.chain.sample_zs_from_zt_and_pred(z_t, p_hat, s_int)
                    if self.typed:
                        labels, E_t = z_s, (z_s.E.argmax(-1) > 0).float()
                    else:
                        E_t = z_s.E.argmax(-1).float()
                    if states is not None:
                        sc = pred.detach().cpu().numpy()
                        new = ((E_t > 0) & ~(E_prev > 0)).cpu().numpy()
                        E_np = (E_prev > 0).cpu().numpy()
                        for j, it in enumerate(chunk):
                            nj = it.n
                            prop = [(int(a), int(b)) for a, b in zip(*np.triu(new[j, :nj, :nj], 1).nonzero())]
                            if not prop:
                                continue
                            # no proposal this step => nothing to retry either: every deferred
                            # pair was illegal at this state when the last call returned
                            states[j], acc, rej = pd_projector.masked_insertions(
                                envs[j], states[j], prop, sc[j, :nj, :nj], pending=pending[j])
                            rejected_ct[j] += len(rej)
                            A = states[j].adj                      # the masked graph IS the state
                            E_np[j, :nj, :nj] = A
                        E_t = torch.from_numpy(E_np).float().to(self.device)
                        if self.typed:
                            # a pair outside the masked graph is not a bond ('none'); a pair
                            # inside it keeps the class the chain sampled for it, also when it was
                            # deferred and is inserted only now (masked_bond_classes)
                            cls, last_cls = masked_bond_classes(z_s.E.argmax(-1), last_cls, E_t > 0)
                            labels.E = F.one_hot(cls, self.dE).float()
                            labels = labels.mask()
                elif self.typed:
                    E_t, labels = self.chain.sample_zs(E_t, labels, out_t, t_int, s_int, m, mask, generator=g,
                                                       cap=cap, pd_guide=guide)
                else:
                    E_t = self.chain.sample_zs(E_t, pred, t_int, s_int, m, mask, generator=g, cap=cap,
                                               pd_guide=guide)
                    if guide is not None and self.chain.last_pd_fallbacks is not None:
                        pd_fb += self.chain.last_pd_fallbacks
                if cap is not None:
                    fallbacks += self.chain.last_fallbacks
            if self.typed:
                # the molecule's labels: elements and charges from the final state; a bond keeps the
                # class it was sampled with, and an edge only the constructive ending added takes
                # the most likely order from the last prediction
                atom_np = labels.X.argmax(-1).cpu().numpy()
                chg_np = labels.charges.argmax(-1).cpu().numpy() if self.dC else None
                if self.categorical:
                    ofree = labels.E.argmax(-1)
                else:
                    ofree = (labels.E.argmax(-1) + 1) * (E_t > 0).long()
                ofree = ofree.cpu().numpy()
                opred = (E_logits[..., 1:].argmax(-1) + 1).cpu().numpy()
            fallbacks = fallbacks.cpu().numpy()
            pd_fb_np = pd_fb.cpu().numpy()
            pred = pred.cpu().numpy()
            E_fin = E_t.cpu().numpy()
            for j, it in enumerate(chunk):
                n = it.n
                idx = (start + j) // n_samples
                if final == "constructive":
                    r = pd_projector.complete_best_of(it.sched, pred[j, :n, :n], rng, k_max=k_max,
                                                      temperature=temperature, backtrack=backtrack,
                                                      property=property,
                                                      start=states[j] if (states is not None and pd_mask_continue) else None)
                    out[idx].append({"adj": r["adj"], "complete": bool(r["complete"]),
                                     "edges_placed": int(r["edges_placed"]), "attempts": int(r.get("attempts", 1)),
                                     "backtracks": int(r.get("backtracks", 0)), "rejected": int(r.get("rejected", 0)),
                                     "capacity_fallbacks": int(fallbacks[j]),
                                     "pd_mask_fallbacks": int(pd_fb_np[j]),
                                     "free_adj": E_fin[j, :n, :n] > 0})
                else:
                    A = E_fin[j, :n, :n] > 0
                    out[idx].append({"adj": A, "complete": True, "edges_placed": int(A.sum() // 2), "attempts": 1,
                                     "capacity_fallbacks": int(fallbacks[j]),
                                     "pd_mask_fallbacks": int(pd_fb_np[j]),
                                     "degrees_match": bool(np.array_equal(A.sum(1), it.f))})
                if self.typed:
                    A = np.asarray(out[idx][-1]["adj"], dtype=bool)
                    of, op = ofree[j, :n, :n], opred[j, :n, :n]
                    out[idx][-1].update(atom=atom_np[j, :n].copy(),
                                        charge=None if chg_np is None else chg_np[j, :n].copy(),
                                        bond=np.where(A, np.where(of > 0, of, op), 0).astype(np.int64))
            if progress:
                print(f"[sample] {min(start + batch_size, len(reps))}/{len(reps)}", flush=True)
        return out


def default_cfg(**over) -> dict:
    """ConStruct's model defaults (configs/model/discrete.yaml) plus this method's settings."""
    cfg = {
        "model": {"version": "hard", "diffusion_steps": 500, "n_layers": 5, "extra_features": True,
                  "guidance": "none",
                  "eigenfeatures": True, "max_degree": 10, "num_eigenvectors": 5, "num_eigenvalues": 9,
                  "num_degree": 10, "cycle_features": True, "nu_e": 1.0,
                  "hidden_mlp_dims": {"X": 256, "E": 128, "y": 128},
                  "hidden_dims": {"dx": 256, "de": 64, "dy": 64, "n_head": 8, "dim_ffX": 256, "dim_ffE": 128,
                                  "dim_ffy": 128},
                  "dropout": 0.1, "dropout_in_and_out": False, "projector": "none", "noise": "switch", "locality": 0.0,
                  # the pairing blocks of the conditioning (conditioning.py). True for new runs; a
                  # cfg without the key is a checkpoint from before them and means False
                  "cond_pairing": True},
        "train": {"lr": 2e-4, "weight_decay": 1e-12, "seed": 0},
        "loss": {"lambda_mask": 1.0, "gamma": 1.0, "q": 10.0,
                 "compliance_loss": "", "gamma_pdm": 1.0, "balance": 0.0,
                 "balance_mode": "value",
                 # grad mode: a batch's gradient ratio enters the running scale clipped to within
                 # this factor of it; 0 = no clipping (balance.py, revision 2)
                 "balance_clip": 10.0},
    }
    for k, v in over.items():
        sec, key = k.split(".")
        cfg[sec][key] = v
    return cfg
