"""Tropical attention, shift-attention, transformer blocks, and MoTE routing."""
from __future__ import annotations

import torch
import torch.nn as nn

from tikitorch.functional import (
    _validate_temperature,
    flash_tropical_attention,
    tropical_asym_score,
    tropical_dot_product,
    tropical_hilbert_score,
    tropical_l1_score,
    tropical_l_inf_score,
    tropical_softmax_asym_score,
    tropical_softmax_dot_product,
    tropical_softmax_hilbert_score,
    tropical_softmax_l_inf_score,
    tropical_softmax_value_gather,
    tropical_softmax_value_pull,
    tropical_softmax_value_pull_iter_topk,
    tropical_softmax_value_pull_min,
    tropical_value_gather,
    tropical_value_pull,
    tropical_value_pull_iter_topk,
    tropical_value_pull_min,
    tropical_value_pull_topk,
)
from .activations import TropicalDropout
from .conv import MorphSSMLayer
from .linear import (
    CompositionalTropicalProjection,
    TropicalDilationModule,
    TropicalLinearModule,
    TropicalTopKModule,
)
from .norm import _make_norm

__all__ = [
    "TropicalAttention", "FlashTropicalAttention", "TropicalShiftAttention",
    "TropicalTransformerBlock", "TropicalRouter", "MoTEBlock",
]


_SCORE_VARIANTS = ("dot_product", "l_inf", "hilbert", "hilbert_asym", "l1")


def _tropical_score(q, k, variant, tau):
    """Tropical attention scores by variant. tau>0 uses the soft relaxation.

    - ``dot_product``: max_d(Q+K) (max-plus inner product; can be K-dominated).
    - ``l_inf``: -max_d|Q-K| (L-infinity distance, symmetric).
    - ``hilbert``: -(max_d - min_d)(Q-K), the tropical/Hilbert *projective* metric
      (translation/scale-invariant, sharp polyhedral boundaries; Hashemi et al.,
      NeurIPS 2025). All three are multiplier-free.
    """
    if variant == "dot_product":
        return (tropical_softmax_dot_product(q, k, tau=tau) if tau > 0
                else tropical_dot_product(q, k))
    if variant == "l_inf":
        return (tropical_softmax_l_inf_score(q, k, tau=tau) if tau > 0
                else tropical_l_inf_score(q, k))
    if variant == "hilbert":
        return (tropical_softmax_hilbert_score(q, k, tau=tau) if tau > 0
                else tropical_hilbert_score(q, k))
    if variant == "hilbert_asym":
        return (tropical_softmax_asym_score(q, k, tau=tau) if tau > 0
                else tropical_asym_score(q, k))
    if variant == "l1":
        # -sum_d|Q-K| is already smooth + dense-gradient, so soft == hard (no
        # logsumexp relaxation needed); the same op for any tau.
        return tropical_l1_score(q, k)
    raise ValueError(f"unknown score_variant {variant!r}; expected one of {_SCORE_VARIANTS}")


_AGG_VARIANTS = ("argmax", "iter_topk", "min", "maxmin", "sinkhorn", "gather")


def _max_pull(v, scores, tau, topk_k, rank_bias, value_topk_k):
    """Max-plus (dilation) value aggregation: argmax / iter-topk, soft on tau>0."""
    if topk_k and topk_k > 1 and rank_bias is not None:
        if tau > 0:
            return tropical_softmax_value_pull_iter_topk(v, scores, k=topk_k, tau=tau, rank_bias=rank_bias)
        return tropical_value_pull_iter_topk(v, scores, k=topk_k, rank_bias=rank_bias)
    if tau > 0:
        return tropical_softmax_value_pull(v, scores, tau=tau)
    if value_topk_k > 1:
        return tropical_value_pull_topk(v, scores, value_topk_k)
    return tropical_value_pull(v, scores)


def _min_pull(v, scores, tau):
    """Min-plus (erosion) value aggregation: out[i,d] = min_j(v[j,d]+scores[i,j])."""
    if tau > 0:
        return tropical_softmax_value_pull_min(v, scores, tau=tau)
    return tropical_value_pull_min(v, scores)


def _causal_mask_scores(scores, fill):
    """Mask future keys (upper triangle, j>i) to ``fill`` on the (..., Lq, Lk) matrix."""
    Lq, Lk = scores.shape[-2], scores.shape[-1]
    m = torch.triu(torch.ones(Lq, Lk, device=scores.device, dtype=torch.bool), diagonal=1)
    return scores.masked_fill(m, fill)


def _sinkhorn_aggregate(v, s_max, tau, sink_eps, sink_iters):
    """Permutation/assignment routing (densifies the gradient + changes the routing
    CLASS from value-copy to assignment). Log-domain Sinkhorn normalizes the score
    graph S into a (causal) doubly-stochastic transport plan P, so EVERY key carries
    column mass -> dense gradient, no dark routes (vs the per-(i,d) argmax scatter).

      train (tau>0): out = P @ V   (soft transport; the P@V is the only train-time
                    multiply, deleted at deploy — north-star: train-relaxation OK)
      deploy (tau=0): out[i] = V[argmax_j logP[i,j]]   (hard gather = a generalized
                    permutation matrix = the tropical-isometric map, zero multiply)

    s_max is already causal-masked (j>i = -inf) by the caller, which makes the
    column normalization a triangular partial-OT (inherent to autoregressive masks).
    Every normalization op is +/-/logsumexp (== tropical_softmax, the on-silicon LUT).
    """
    logP = s_max / max(sink_eps, 1e-6)
    for _ in range(sink_iters):
        logP = logP - torch.logsumexp(logP, dim=-1, keepdim=True)   # rows: over keys j
        col = torch.logsumexp(logP, dim=-2, keepdim=True)           # cols: over queries i
        logP = logP - torch.nan_to_num(col, neginf=0.0)             # masked cols (all -inf) -> no-op
    if tau > 0:
        P = torch.nan_to_num(logP.exp(), nan=0.0)                   # masked entries -> 0
        return torch.einsum("...ij,...jd->...id", P, v)
    # deploy: hard per-query assignment (cheap discriminator; auction would enforce
    # a strict bijection — not needed for the prototype).
    pi = logP.argmax(dim=-1)                                        # (..., Lq)
    return torch.gather(v, -2, pi.unsqueeze(-1).expand(*pi.shape, v.shape[-1]))


def _tropical_aggregate(v, scores, variant, tau, topk_k, rank_bias, value_topk_k,
                        causal=False, sink_eps=1.0, sink_iters=5):
    """Aggregate values by tropical attention scores, by variant. tau>0 = soft.

    - ``argmax`` (default): per-(query,dim) single argmax (max-plus) over keys
      (``value_topk_k>1`` is a legacy mean-pull softening). The historical path.
    - ``iter_topk``: iterative-argmax winner-exclusion top-k, SUM-combined with an
      optional additive per-rank bias -- strictly multiplier-free, denser grad.
    - ``min``: min-plus (erosion) pull -- the natural primitive for *min*-plus DPs
      (shortest path, min-coin-change) that a pure max-plus aggregator can't express.
    - ``maxmin``: split the head dim in half -- max-plus on one half, min-plus on
      the other -- so one model carries BOTH semirings (a MaxPlusMin-style universal
      aggregator). Each half uses the full scores.
    All anneal soft<->hard on ``tau``; ``argmax``/``iter_topk`` reduce to the single
    argmax at k=1, and ``min`` is the (min,+) twin via -max(-.). Causal masking is
    applied here so it is semiring-correct: max-plus paths mask future keys with
    -inf (max ignores them); min-plus paths mask with +inf (min ignores them).
    """
    NEG, POS = float("-inf"), float("inf")
    s_max = _causal_mask_scores(scores, NEG) if causal else scores
    s_min = _causal_mask_scores(scores, POS) if causal else scores
    if variant == "iter_topk":
        rb = rank_bias if rank_bias is not None else None
        if tau > 0:
            return tropical_softmax_value_pull_iter_topk(v, s_max, k=topk_k, tau=tau, rank_bias=rb)
        return tropical_value_pull_iter_topk(v, s_max, k=topk_k, rank_bias=rb)
    if variant == "min":
        return _min_pull(v, s_min, tau)
    if variant == "maxmin":
        d = v.shape[-1]
        h = d // 2
        if h == 0:                                  # too small to split -> max-plus
            return _max_pull(v, s_max, tau, 1, None, value_topk_k)
        hi = _max_pull(v[..., :h], s_max, tau, 1, None, value_topk_k)
        lo = _min_pull(v[..., h:], s_min, tau)
        return torch.cat([hi, lo], dim=-1)
    if variant == "sinkhorn":
        return _sinkhorn_aggregate(v, s_max, tau, sink_eps, sink_iters)
    if variant == "gather":
        # argmax-GATHER: the deploy-pure limit of softmax ATTENTION (ONE key per
        # query, shared across dims) -- NOT the per-dim max-plus matmul below.
        # train (tau>0): softmax(scores)@V dense-gradient relaxation; deploy
        # (tau=0): V[argmax_j scores] (zero multiply). s_max already has future
        # keys at -inf, correct for both softmax (->0 weight) and argmax.
        if tau > 0:
            return tropical_softmax_value_gather(v, s_max, tau=tau)
        return tropical_value_gather(v, s_max)
    # "argmax" (default)
    if tau > 0:
        return tropical_softmax_value_pull(v, s_max, tau=tau)
    if value_topk_k > 1:
        return tropical_value_pull_topk(v, s_max, value_topk_k)
    return tropical_value_pull(v, s_max)


class TropicalAttention(nn.Module):
    """Tropical multi-head attention with non-separable Q-K scoring.

    For each head h, query position i, output dim d:
        score_{i,j}  = max_d' (Q_{i,d'}^h + K_{j,d'}^h)
        out_{i,d}^h  = max_j  (V_{j,d}^h + score_{i,j})

    The scoring is a tropical (max-plus) inner product — depends on both Q and
    K. Each output dimension d picks its own argmax over keys j, so different
    output coordinates can attend to different tokens.

    Soft / hard switch via tau:
        tau == 0  : hard max (custom autograd, sparse gradients, FPGA-mappable).
        tau > 0   : soft logsumexp (dense gradients, training only).

    Use set_tau(...) for annealing during training.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0,
                 tau: float = 0.0, use_standard_proj: bool = False,
                 score_variant: str = "dot_product",
                 proj_variant: str = "dilation",
                 proj_d_intermediate=None,
                 proj_topk_k: int = 4,
                 value_topk_k: int = 1,
                 proj_init_identity: bool = False,
                 agg_variant: str = "argmax",
                 agg_topk_k: int = 2,
                 n_hops: int = 1,
                 sink_eps: float = 1.0,
                 sink_iters: int = 5,
                 use_flash: bool = False):
        super().__init__()
        if n_heads < 1:
            raise ValueError(f"n_heads must be positive, got {n_heads}")
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        if score_variant not in _SCORE_VARIANTS:
            raise ValueError(
                f"score_variant must be one of {_SCORE_VARIANTS}, got {score_variant!r}"
            )
        if proj_variant not in ("dilation", "compositional", "topk"):
            raise ValueError(
                "proj_variant must be 'dilation', 'compositional', or 'topk', "
                f"got {proj_variant!r}"
            )
        if agg_variant not in _AGG_VARIANTS:
            raise ValueError(
                f"agg_variant must be one of {_AGG_VARIANTS}, got {agg_variant!r}"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.tau = _validate_temperature(tau, allow_zero=True)
        # value_topk_k > 1 softens the HARD (tau==0) value pull: each output
        # (i, d) averages its k best keys instead of its single argmax, so the
        # gradient flows to k keys -- denser, still add/compare-only (no
        # multiply). An ablation knob; whether it helps is task-dependent.
        self.value_topk_k = value_topk_k
        # score_variant:
        #   "dot_product" — max-plus inner product max_d(Q + K) (variant b).
        #   "l_inf"       — negative L_inf distance -max_d|Q - K| (variant c).
        self.score_variant = score_variant
        # proj_variant:
        #   "dilation"      — single TropicalDilationModule (1-of-d, baseline).
        #   "compositional" — Dilation -> Erosion (tropical rational, Fix A).
        #   "topk"          — TropicalTopKModule (K-of-d aggregation, Fix B).
        self.proj_variant = proj_variant
        self.proj_d_intermediate = proj_d_intermediate
        self.proj_topk_k = proj_topk_k
        # Seed dilation projections as identity (fixes the value-collapse where a
        # uniform-init single dilation loses per-dim diversity; see
        # TropicalDilationModule.init_identity). Off by default (preserves prior
        # behavior); the algorithmic reasoner turns it on.
        self.proj_init_identity = proj_init_identity
        # Value-aggregation variant: "argmax" (per-dim single argmax, default,
        # preserves prior results) or "iter_topk" (iterative-argmax winner-
        # exclusion top-k, SUM-combined -- strictly multiplier-free, denser grad).
        self.agg_variant = agg_variant
        self.agg_topk_k = agg_topk_k
        # n_hops>1: Bellman-Ford diffusion — iterate the value state through the
        # content score graph S for n_hops rounds so information routes along best
        # PATHS of length <= n_hops between every token pair (tropical matrix
        # powers / shortest-path closure). Purely max-plus, data-dependent,
        # all-pairs; fills the conv mixer's fixed-receptive-field gap. n_hops=1 is
        # the historical single-hop attention (bit-exact).
        self.n_hops = n_hops
        # Sinkhorn/assignment routing (agg_variant="sinkhorn"): entropic temperature
        # + #normalization iterations. train soft transport -> deploy hard permutation.
        self.sink_eps = sink_eps
        self.sink_iters = sink_iters
        self.use_flash = bool(use_flash)
        # Closed learnable per-rank additive offset for iter_topk (b_0 := 0).
        self.rank_bias = (nn.Parameter(torch.zeros(agg_topk_k))
                          if agg_variant == "iter_topk" else None)

        if use_standard_proj:
            # Mechanism-isolation test mode (closure broken by multiplications).
            self.q_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)
            self.out_proj = nn.Linear(d_model, d_model, bias=False)
        else:
            self.q_proj = self._make_proj(d_model, d_model)
            self.k_proj = self._make_proj(d_model, d_model)
            self.v_proj = self._make_proj(d_model, d_model)
            self.out_proj = self._make_proj(d_model, d_model)
        self.use_standard_proj = use_standard_proj

    def _make_proj(self, in_dim: int, out_dim: int) -> nn.Module:
        """Construct a tropical projection per self.proj_variant."""
        if self.proj_variant == "dilation":
            return TropicalDilationModule(
                in_dim,
                out_dim,
                use_softmax=self.tau > 0,
                tau=self.tau,
                init_identity=self.proj_init_identity,
            )
        if self.proj_variant == "compositional":
            return CompositionalTropicalProjection(
                in_dim, out_dim,
                d_intermediate=self.proj_d_intermediate,
                tau=self.tau,
            )
        if self.proj_variant == "topk":
            return TropicalTopKModule(in_dim, out_dim, k=self.proj_topk_k,
                                      tau=self.tau)
        raise ValueError(self.proj_variant)

    def set_tau(self, tau: float) -> None:
        """Anneal soft <-> hard. tau=0 is hard tropical (closure-preserving).

        Propagates tau into projection sub-modules that support it (compositional).
        """
        self.tau = _validate_temperature(tau, allow_zero=True)
        # Cascade tau into sub-projections that respect it.
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            if hasattr(proj, "set_tau"):
                proj.set_tau(tau)

    def forward(self, x: torch.Tensor, causal_mask: bool = False) -> torch.Tensor:
        B, L, D = x.shape
        H, Dh = self.n_heads, self.d_head

        # Project. Standard nn.Linear and Compositional/TopK projections accept
        # N-D input directly. Legacy TropicalDilationModule expects 2-D, so
        # reshape only in that case.
        if self.proj_variant == "dilation" and not self.use_standard_proj:
            q = self.q_proj(x.reshape(B * L, D)).reshape(B, L, H, Dh).transpose(1, 2)
            k = self.k_proj(x.reshape(B * L, D)).reshape(B, L, H, Dh).transpose(1, 2)
            v = self.v_proj(x.reshape(B * L, D)).reshape(B, L, H, Dh).transpose(1, 2)
        else:
            q = self.q_proj(x).reshape(B, L, H, Dh).transpose(1, 2)
            k = self.k_proj(x).reshape(B, L, H, Dh).transpose(1, 2)
            v = self.v_proj(x).reshape(B, L, H, Dh).transpose(1, 2)
        # q, k, v: (B, H, L, Dh)

        if (
            self.use_flash
            and self.tau == 0.0
            and self.n_hops <= 1
            and self.value_topk_k <= 1
            and self.score_variant in ("hilbert", "dot_product", "l_inf")
            and self.agg_variant in ("argmax", "min", "maxmin")
        ):
            out = flash_tropical_attention(
                q, k, v,
                score_variant=self.score_variant,
                agg_variant=self.agg_variant,
                causal=causal_mask,
            )
        else:
            scores = _tropical_score(q, k, self.score_variant, self.tau)
            h = v
            for _hop in range(max(1, self.n_hops)):
                pull = _tropical_aggregate(h, scores, self.agg_variant, self.tau,
                                           self.agg_topk_k, self.rank_bias, self.value_topk_k,
                                           causal=causal_mask,
                                           sink_eps=self.sink_eps, sink_iters=self.sink_iters)
                h = pull if self.n_hops <= 1 else torch.maximum(h, pull)
            out = h
        # out: (B, H, L, Dh) — each (i, d) picks its own j* (or its k best).

        out = out.transpose(1, 2).reshape(B, L, D)
        if self.proj_variant == "dilation" and not self.use_standard_proj:
            out = self.out_proj(out.reshape(B * L, D)).reshape(B, L, D)
        else:
            out = self.out_proj(out)
        return out


class FlashTropicalAttention(TropicalAttention):
    """SRAM/register-tiled projective Tropical Attention module (Hashemi et al., 2025).

    Convenience subclass of :class:`TropicalAttention` defaulting to the Hilbert
    projective metric (``score_variant="hilbert"``) and fused online key-block
    reduction (``use_flash=True``), retaining **0 B float activations** and
    ``O(B * H * L * D_head)`` linear-in-length discrete routes without materializing
    ``O(B * H * L^2 * D_head)`` 4-D tensors or ``O(B * H * L^2)`` score matrices.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        tau: float = 0.0,
        use_standard_proj: bool = False,
        score_variant: str = "hilbert",
        proj_variant: str = "dilation",
        proj_d_intermediate=None,
        proj_topk_k: int = 4,
        proj_init_identity: bool = False,
        agg_variant: str = "argmax",
    ):
        super().__init__(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            tau=tau,
            use_standard_proj=use_standard_proj,
            score_variant=score_variant,
            proj_variant=proj_variant,
            proj_d_intermediate=proj_d_intermediate,
            proj_topk_k=proj_topk_k,
            value_topk_k=1,
            proj_init_identity=proj_init_identity,
            agg_variant=agg_variant,
            n_hops=1,
            use_flash=True,
        )


class TropicalShiftAttention(nn.Module):
    """Tropical attention with **no projections** — additive position shifts.

    Motivation. In the tropical semiring, classical multiplication becomes
    standard addition. So a "rotation" of the query vector — which in the
    real semiring is ``q -> R q`` (a multiplicative isometry) — becomes a
    *translation* in tropical algebra: ``q -> q + p``. This is the additive
    analogue of RoPE's rotary embeddings.

    Mathematical structure. The only tropical-isometric linear maps are
    generalized permutation matrices (one finite entry per row/column);
    everything else is non-isometric and either contracts or expands.
    Free ``nn.Linear`` projections in standard attention have no tropical
    counterpart that matches their expressivity *while preserving closure*.
    Consequence: the right "tropical projection" isn't a learned matrix at
    all — it's a learned *shift*. Q and K diverge from the same input via
    independent per-position shift streams; V passes through unchanged.

    Mechanism (variant b — max-plus dot product, applied per head):
        Q[m, d] = x[m, d] + s_q[m, d]      # additive Q-shift at position m
        K[n, d] = x[n, d] + s_k[n, d]      # additive K-shift at position n
        V[n, d] = x[n, d]                   # value passes through
        score[m, n] = max_d (Q[m, d] + K[n, d])
        out[m, d] = max_n (V[n, d] + score[m, n])

    With opposite signs (s_q[m, d] = +m·g[d], s_k[m, d] = -m·g[d]) the
    score is sensitive to *relative* position (m - n)·g[d] — the additive
    analogue of RoPE's relative-rotation property, and the key to **length
    extrapolation** (the score depends on the offset m-n, not absolute
    positions, so it is well-defined for L beyond ``max_seq_len``). With
    independent ``nn.Embedding``-parameterized shifts (``shift_mode='free'``),
    the model learns whatever shift pattern best fits the task.

    Closure. Every operation is +/max/min — no multiplications, no projection
    matrices, no norms inside the attention. The ``rope_relative`` ramp
    ``p·g[d]`` is built by *cumulative addition* of ``g`` (not a multiply), so
    even that path stays strictly multiplier-free / FPGA-mappable. Pure tropical.
    """

    def __init__(self, d_model: int, n_heads: int, max_seq_len: int,
                 tau: float = 0.0, score_variant: str = "dot_product",
                 shift_mode: str = "free",
                 agg_variant: str = "argmax", agg_topk_k: int = 2,
                 use_flash: bool = False):
        super().__init__()
        if n_heads < 1:
            raise ValueError(f"n_heads must be positive, got {n_heads}")
        if d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
            )
        if score_variant not in _SCORE_VARIANTS:
            raise ValueError(
                f"score_variant must be one of {_SCORE_VARIANTS}, got {score_variant!r}"
            )
        if shift_mode not in ("free", "rope_relative"):
            raise ValueError(
                f"shift_mode must be 'free' or 'rope_relative', got {shift_mode!r}"
            )
        if agg_variant not in _AGG_VARIANTS:
            raise ValueError(
                f"agg_variant must be one of {_AGG_VARIANTS}, got {agg_variant!r}"
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.max_seq_len = max_seq_len
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.score_variant = score_variant
        self.shift_mode = shift_mode
        self.agg_variant = agg_variant
        self.agg_topk_k = agg_topk_k
        self.use_flash = bool(use_flash)
        self.rank_bias = (nn.Parameter(torch.zeros(agg_topk_k))
                          if agg_variant == "iter_topk" else None)

        if shift_mode == "free":
            # Independent learnable shift per (position, dim) for Q and K.
            self.shift_q = nn.Embedding(max_seq_len, d_model)
            self.shift_k = nn.Embedding(max_seq_len, d_model)
            nn.init.zeros_(self.shift_q.weight)
            nn.init.zeros_(self.shift_k.weight)
        else:  # "rope_relative"
            # Single learnable g[d] vector. Shifts are m·g for Q, -m·g for K
            # so the score depends only on (m - n)·g[d].
            self.g = nn.Parameter(torch.zeros(d_model))

    def set_tau(self, tau: float) -> None:
        self.tau = _validate_temperature(tau, allow_zero=True)

    def _make_shifts(self, L: int, device):
        positions = torch.arange(L, device=device)
        if self.shift_mode == "free":
            return self.shift_q(positions), self.shift_k(positions)
        # rope_relative: shift[p] = p * g[d], the relative-position ramp. Built by
        # CUMULATIVE ADDITION of g (repeated add), NOT a multiply -- so the path
        # stays closure-clean / FPGA-mappable while keeping g trainable and the
        # score dependent only on (m - n)*g. (A naive `m * g` is a real multiply.)
        g = self.g.to(device)
        ramp = torch.cumsum(g.unsqueeze(0).expand(L, -1), dim=0)   # [1g, 2g, ..., Lg]
        shift = torch.cat([torch.zeros(1, g.shape[0], device=device, dtype=g.dtype),
                           ramp[:-1]], dim=0)                      # [0, 1g, ..., (L-1)g]
        return shift, -shift

    def forward(self, x: torch.Tensor, causal_mask: bool = False) -> torch.Tensor:
        B, L, D = x.shape
        H, Dh = self.n_heads, self.d_head

        s_q, s_k = self._make_shifts(L, x.device)  # each (L, D)
        q = (x + s_q.unsqueeze(0)).reshape(B, L, H, Dh).transpose(1, 2)
        k = (x + s_k.unsqueeze(0)).reshape(B, L, H, Dh).transpose(1, 2)
        v = x.reshape(B, L, H, Dh).transpose(1, 2)
        # q, k, v: (B, H, L, Dh)

        if (
            self.use_flash
            and self.tau == 0.0
            and self.score_variant in ("hilbert", "dot_product", "l_inf")
            and self.agg_variant in ("argmax", "min", "maxmin")
        ):
            out = flash_tropical_attention(
                q, k, v,
                score_variant=self.score_variant,
                agg_variant=self.agg_variant,
                causal=causal_mask,
            )
        else:
            scores = _tropical_score(q, k, self.score_variant, self.tau)
            out = _tropical_aggregate(v, scores, self.agg_variant, self.tau,
                                      self.agg_topk_k, self.rank_bias, value_topk_k=1,
                                      causal=causal_mask)
        # No out-projection — the head/output stage in the surrounding model
        # consumes the attention output directly.
        return out.transpose(1, 2).reshape(B, L, D)


class TropicalTransformerBlock(nn.Module):
    """Tropical transformer block: norm -> attention -> residual -> norm -> tropical FFN -> residual.

    use_shift_attn=True swaps the projected ``TropicalAttention`` for the
    closure-preserving ``TropicalShiftAttention`` (no Q/K/V projections).
    Requires max_seq_len for the shift embedding tables.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1,
                 tau: float = 0.0, use_shift_attn: bool = False,
                 max_seq_len=None,
                 score_variant: str = "dot_product",
                 shift_mode: str = "free", norm_type: str = "tropical",
                 proj_init_identity: bool = False,
                 agg_variant: str = "argmax", agg_topk_k: int = 2,
                 use_flash: bool = False):
        super().__init__()
        self.norm1 = _make_norm(norm_type, d_model)
        if use_shift_attn:
            if max_seq_len is None:
                raise ValueError("use_shift_attn=True requires max_seq_len")
            self.attn = TropicalShiftAttention(
                d_model, n_heads, max_seq_len=max_seq_len,
                tau=tau, score_variant=score_variant,
                shift_mode=shift_mode,
                agg_variant=agg_variant, agg_topk_k=agg_topk_k,
                use_flash=use_flash,
            )
        else:
            self.attn = TropicalAttention(d_model, n_heads, dropout=dropout, tau=tau,
                                          score_variant=score_variant,
                                          proj_init_identity=proj_init_identity,
                                          agg_variant=agg_variant, agg_topk_k=agg_topk_k,
                                          use_flash=use_flash)
        self.norm2 = _make_norm(norm_type, d_model)

        # Tropical FFN: Dilation (max-plus) -> Erosion (min-plus) = tropical rational
        self.ffn_up = TropicalDilationModule(
            d_model, d_ff, use_softmax=tau > 0, tau=tau
        )
        self.ffn_down = TropicalLinearModule(
            d_ff, d_model, use_softmin=tau > 0, tau=tau
        )
        self.dropout = TropicalDropout(dropout) if dropout > 0 else nn.Identity()

    def set_tau(self, tau: float) -> None:
        self.attn.set_tau(tau)
        # Thread tau into the FFN too -- otherwise the tropical FFN stays hard
        # through the whole soft->hard curriculum (soft-anneal freeze).
        self.ffn_up.set_tau(tau)
        self.ffn_down.set_tau(tau)

    def forward(self, x: torch.Tensor, causal_mask: bool = False) -> torch.Tensor:
        B, L, D = x.shape

        # Tropical attention with pre-norm
        h = self.norm1(x)
        attn_out = self.attn(h, causal_mask=causal_mask)
        x = x + self.dropout(attn_out)

        # Tropical FFN with pre-norm
        h = self.norm2(x)
        # Reshape for 2D tropical ops
        h_flat = h.reshape(B * L, D)
        ffn_out = self.ffn_up(h_flat)    # dilation (max-plus) — convex piecewise-affine
        ffn_out = self.ffn_down(ffn_out)  # erosion (min-plus) — makes it tropical rational
        ffn_out = ffn_out.reshape(B, L, D)
        x = x + self.dropout(ffn_out)

        return x


class TropicalRouter(nn.Module):
    """Routes tokens to experts using tropical argmax patterns.

    A small TropicalDilationModule projects tokens to a low-dim routing space.
    The argmax indices from the max-plus operation form a discrete routing
    signature. Hashing these indices (via addition + modulo) produces expert IDs.

    Operations: additions + comparisons + modulo — algebraically closed
    (modulo is a bitwise mask for power-of-2 n_experts on FPGA).
    """

    def __init__(self, d_model: int, d_router: int, n_experts: int):
        super().__init__()
        self.d_model = d_model
        self.d_router = d_router
        self.n_experts = n_experts
        self.proj = TropicalDilationModule(d_model, d_router, use_softmax=False)

    def forward(self, x: torch.Tensor):
        """Route tokens to experts.

        Args:
            x: (total_tokens, d_model)
        Returns:
            expert_ids: (total_tokens,) — integer in [0, n_experts)
            aux_loss: scalar — load-balancing loss
        """
        # Get argmax indices from tropical dilation
        _, indices = self.proj.forward_with_indices(x)  # (total_tokens, d_router)

        # Hash indices to expert ID: sum of indices + positional offset mod n_experts
        # Positional offset breaks hash collisions from interleaved RVQ tokens
        # This is additions + modulo — algebraically closed
        pos_offset = torch.arange(x.shape[0], device=x.device) % self.n_experts
        expert_ids = (indices.sum(dim=-1) + pos_offset) % self.n_experts  # (total_tokens,)

        # Load-balancing auxiliary loss -- a TRAINING-only MoE regularizer (and its
        # squared-fraction term is the one non-closed op in MoTE). Skip it at
        # inference so the deployed forward is multiplier-free by construction.
        if self.training:
            aux_loss = self._load_balance_loss(expert_ids, x.shape[0])
        else:
            aux_loss = expert_ids.new_zeros((), dtype=torch.float32)

        return expert_ids, aux_loss

    def _load_balance_loss(self, expert_ids: torch.Tensor, n_tokens: int) -> torch.Tensor:
        """Compute load-balancing loss to encourage uniform expert utilization.

        Standard MoE L2 balance loss: n_experts * sum(frac_e^2).
        Minimum (uniform) = 1.0; maximum (all to one expert) = n_experts.
        """
        # Count tokens per expert
        counts = torch.zeros(self.n_experts, device=expert_ids.device)
        counts.scatter_add_(0, expert_ids, torch.ones_like(expert_ids, dtype=counts.dtype))
        fractions = counts / max(n_tokens, 1)
        return self.n_experts * (fractions ** 2).sum()


class MoTEBlock(nn.Module):
    """Dispatch tokens to experts and gather results.

    Each token goes to exactly one expert (hard routing).
    No weighted combination — pure indexing, zero multiplications.
    """

    def __init__(
        self,
        d_model: int,
        n_experts: int,
        expert_type: str = "transformer",
        expert_layers: int = 1,
        d_ff: int = 512,
        n_heads: int = 4,
        kernel_size: int = 7,
        dropout: float = 0.1,
        d_router: int = 32,
        use_soft: bool = True,
        tau: float = 1.0,
        capacity_factor: float = 1.5,
        use_shift_attn: bool = False,
        max_seq_len=None,
        score_variant: str = "dot_product",
    ):
        super().__init__()
        self.n_experts = n_experts
        self.capacity_factor = capacity_factor

        self.router = TropicalRouter(d_model, d_router, n_experts)

        # Build experts
        self.experts = nn.ModuleList()
        for _ in range(n_experts):
            if expert_type == "transformer":
                # Stack of TropicalTransformerBlocks. With use_shift_attn=True
                # the experts are fully closure-preserving (no Q/K/V projections).
                layers = nn.ModuleList([
                    TropicalTransformerBlock(
                        d_model, n_heads, d_ff, dropout,
                        tau=tau if use_soft else 0.0,
                        use_shift_attn=use_shift_attn,
                        max_seq_len=max_seq_len,
                        score_variant=score_variant,
                    )
                    for _ in range(expert_layers)
                ])
                self.experts.append(layers)
            elif expert_type == "morph":
                # Stack of MorphSSMLayer
                layers = nn.ModuleList([
                    MorphSSMLayer(
                        d_model, kernel_size, dilation=1,
                        mode="dilation" if j % 2 == 0 else "erosion",
                        dropout=dropout, use_soft=use_soft, tau=tau,
                    )
                    for j in range(expert_layers)
                ])
                self.experts.append(layers)
            else:
                raise ValueError(f"Unknown expert_type: {expert_type}")

        self.expert_type = expert_type

    def forward(self, x: torch.Tensor):
        """Dispatch tokens to experts and gather results.

        For morph experts, tokens routed to the same expert are processed
        as a contiguous sequence (not individually), so the morphological
        convolutions have temporal context within each expert.

        Args:
            x: (B, L, D) — input tensor
        Returns:
            output: (B, L, D) — expert-processed output
            aux_loss: scalar — load-balancing loss
        """
        B, L, D = x.shape
        x_flat = x.reshape(B * L, D)

        # Route
        expert_ids, aux_loss = self.router(x_flat)

        # Dispatch and process. Initialize from the input so any token that is
        # not routed (or is dropped by the capacity cap) passes through as a
        # residual instead of becoming a zero vector -- otherwise small shapes
        # where max_tokens rounds to 0 would zero the whole block.
        output = x_flat.clone()

        for e_idx in range(self.n_experts):
            mask = expert_ids == e_idx
            if not mask.any():
                continue

            # Apply capacity factor: cap tokens per expert
            token_indices = mask.nonzero(as_tuple=True)[0]
            # Floor to >=1 so small shapes (capacity_factor*B*L/n_experts < 1)
            # do not silently drop every routed token.
            max_tokens = max(1, int(self.capacity_factor * B * L / self.n_experts))
            if len(token_indices) > max_tokens:
                token_indices = token_indices[:max_tokens]

            tokens_e = x_flat[token_indices]  # (n_e, D)
            if len(token_indices) == 0:
                continue

            # Process through expert layers as a SEQUENCE (not individual tokens)
            # This gives morph conv experts temporal context within each expert batch
            h = tokens_e.unsqueeze(0)  # (1, n_e, D) — single batch, n_e length sequence
            if self.expert_type == "transformer":
                for layer in self.experts[e_idx]:
                    h = layer(h, causal_mask=False)
            else:
                for layer in self.experts[e_idx]:
                    h = layer(h)
            tokens_out = h.squeeze(0)  # (n_e, D)

            output[token_indices] = tokens_out

        return output.reshape(B, L, D), aux_loss
