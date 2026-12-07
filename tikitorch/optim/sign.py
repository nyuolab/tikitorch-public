"""Sign-, shift-, counter-, and error-feedback optimizers."""
from __future__ import annotations

import torch
import torch.optim as toptim

_POW2_CACHE: dict = {}


def _pow2_table(K: int, device, dtype) -> torch.Tensor:
    """Constant ``[2^0, 2^-1, ..., 2^-K]`` table (a ROM on FPGA), cached per device.

    Built from Python floats via a tensor constructor -- no traced ``aten.pow`` /
    multiply -- so indexing ``table[shift]`` is a pure gather (closed).
    """
    key = (K, device, dtype)
    tbl = _POW2_CACHE.get(key)
    if tbl is None:
        tbl = torch.tensor([2.0 ** -k for k in range(K + 1)], device=device, dtype=dtype)
        _POW2_CACHE[key] = tbl
    return tbl

__all__ = ["SignSGD", "TropicalSGD", "PureTropicalSGD", "EFTropicalSGD"]


def _arshift(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Arithmetic right shift by ``bits`` on a signed integer tensor.

    Implemented as floor-division by ``2**bits`` so the truncation floors toward
    -inf for negative values -- exactly the two's-complement arithmetic-shift
    semantics of the FPGA fabric. This truncation is load-bearing: it is the
    reason an integer-momentum EMA collapses to zero on small gradients where a
    float EMA would not, and modeling it is what makes the CPU optimizer a
    faithful predictor of the silicon update (not an optimistic one).
    """
    return torch.div(x, 1 << bits, rounding_mode="floor")


class SignSGD(toptim.Optimizer):
    """SignSGD: update direction uses the sign of each gradient.

    W -= lr * sign(grad)

    With ``momentum=0`` the direction is in ``{-1, 0, +1}``. A shift-only
    realization additionally requires a suitable step size and no ordinary
    weight-decay boundary; audit the actual configuration.

    NOTE (closure caveat, hole H7): the optional ``momentum`` path uses a FLOAT
    EMA ``m = beta*m + (1-beta)*grad`` (``buf.mul_(momentum)`` below), which is a
    data-dependent multiply and is therefore **not** zero-DSP. For a strictly
    multiplier-free momentum use :class:`TropicalLion` (sign of an integer
    fixed-point momentum) or :class:`PureTropicalSGD` (integer-counter momentum).
    """

    def __init__(self, params, lr=1e-3, momentum=0.0, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if weight_decay != 0:
                    grad = grad.add(p, alpha=weight_decay)

                if momentum != 0:
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(grad, alpha=1 - momentum)
                    p.add_(torch.sign(buf), alpha=-lr)
                else:
                    p.add_(torch.sign(grad), alpha=-lr)

        return loss


class PureTropicalSGD(toptim.Optimizer):
    """Counter-momentum optimizer with power-of-two-oriented update options.

    With ``adaptive=False``, the intended fixed-point algorithm uses comparisons,
    additions, counters, and power-of-two shifts. The eager implementation and a
    physical kernel must be audited separately. ``momentum_bits`` must be in
    ``[0, 6]`` for int8 counter safety.

    Features (individually toggleable):
      1. Integer counter momentum: bounded leaky integrator of gradient signs.
         Replaces EMA (which needs mul) with increment/decrement/decay-toward-zero.
      2. LFSR noise injection: adds pseudo-random noise before sign extraction
         to smooth tropical hypersurface boundaries and escape dead cells.
      3. Power-of-2 learning rate: lr = 2^{-lr_shift}, applied as bit-shift on FPGA.
      4. Sign-L1 adaptive rates (``adaptive=True``): **EXPERIMENTAL, NOT closed.**
         This path uses ``v.median()`` (a sort), a data-dependent divide
         (``v / v_median``), and ``log2`` — genuine multiplies/transcendentals, so
         it is NOT zero-DSP. Leave ``adaptive=False`` for the multiplier-free loop.

    Args:
        params (Iterable[Tensor]): model parameters.
        lr_shift (int): learning rate = 2^{-lr_shift} (default 10 -> lr~=0.001).
        momentum_bits (int): counter bound = 2^momentum_bits - 1. 0 disables
            momentum.
        noise_scale (float): LFSR noise magnitude. 0 disables noise injection.
        adaptive (bool): enable sign-L1 adaptive rate scaling.
        adaptive_bits (int): number of rate tiers (buckets) for adaptive scaling.
        weight_decay_shift (int): weight decay = 2^{-shift}. 0 disables decay.
    """

    def __init__(self, params, lr_shift=10, momentum_bits=4, decay_every=8,
                 noise_scale=0.0, adaptive=False, adaptive_bits=3,
                 weight_decay_shift=0):
        # The momentum counter is int8; momentum_bits>6 lets counter.add_ wrap
        # 127->-128 before the clamp (and abs(-128) overflow in decay), flipping
        # the update sign. Cap to keep the counter in safe int8 range.
        if not 0 <= momentum_bits <= 6:
            raise ValueError("momentum_bits must be in [0, 6] (int8 counter safety)")
        lr = 2.0 ** (-lr_shift)
        defaults = dict(
            lr=lr, lr_shift=lr_shift,
            momentum_bits=momentum_bits,
            decay_every=decay_every,
            noise_scale=noise_scale,
            adaptive=adaptive, adaptive_bits=adaptive_bits,
            weight_decay_shift=weight_decay_shift,
        )
        super().__init__(params, defaults)
        self._step_count = 0

    def state_dict(self):
        sd = super().state_dict()
        sd["tt_step_count"] = self._step_count
        return sd

    def load_state_dict(self, state_dict):
        # The base Optimizer casts state tensors to the (float) param dtype on
        # load, which corrupts the int8 momentum counter (bit-shift decay then
        # raises rshift-not-implemented-for-Float). Re-coerce after load, and
        # restore the decay-phase step counter for bit-continuous resume.
        sd = dict(state_dict)
        self._step_count = sd.pop("tt_step_count", 0)
        super().load_state_dict(sd)
        for st in self.state.values():
            mc = st.get("momentum_counter")
            if mc is not None and mc.dtype != torch.int8:
                st["momentum_counter"] = mc.to(torch.int8)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._step_count += 1

        for group in self.param_groups:
            lr = group["lr"]
            m_bits = group["momentum_bits"]
            decay_every = group["decay_every"]
            noise_scale = group["noise_scale"]
            adaptive = group["adaptive"]
            adaptive_bits = group["adaptive_bits"]
            wd_shift = group["weight_decay_shift"]

            max_counter = (1 << m_bits) - 1 if m_bits > 0 else 0
            # Periodic decay: halve counters every decay_every steps (per-group;
            # recomputed here so groups with different decay_every don't
            # cross-contaminate). On FPGA: arithmetic right-shift, 0 LUTs.
            do_decay = decay_every > 0 and self._step_count % decay_every == 0

            for p in group["params"]:
                if p.grad is None:
                    continue

                grad = p.grad

                # --- Weight decay via bit-shift (addition only) ---
                # On FPGA: arithmetic right-shift of fixed-point weight
                # In PyTorch simulation: multiply by 2^{-shift} (exact power-of-2)
                if wd_shift > 0:
                    decay_rate = 2.0 ** (-wd_shift)
                    grad = grad.add(p, alpha=decay_rate)

                # --- LFSR noise injection ---
                # Smooths tropical hypersurface boundaries
                # On FPGA: ~20 LUTs for an LFSR, practically free
                if noise_scale > 0:
                    noise = torch.empty_like(grad).uniform_(-noise_scale, noise_scale)
                    grad = grad + noise

                # --- Adaptive learning rate (sign-L1) ---
                # Track running max absolute gradient, bucket into 2^k tiers
                effective_lr = lr
                if adaptive:
                    state = self.state[p]
                    if "v_max" not in state:
                        state["v_max"] = torch.zeros_like(p)
                    v = state["v_max"]
                    # Tropical max update: v = max(v/2, |grad|). The v*0.5 here is a genuine
                    # bit-shift, BUT this whole `adaptive` branch is NOT zero-DSP — the median
                    # (sort), v/v_median (divide), and log2 (transcendental) below are real ops,
                    # which is why the docstring marks adaptive=True EXPERIMENTAL / not closed.
                    v.copy_(torch.max(v * 0.5, grad.abs()))
                    # Bucket into power-of-2 tiers: tier = floor(log2(v / v_median))
                    # Clamp to [-adaptive_bits, adaptive_bits] range
                    v_median = v.median().clamp(min=1e-8)
                    ratio = v / v_median
                    # log2 via frexp is cheap; on FPGA just read the exponent bits
                    tier = torch.log2(ratio.clamp(min=2.0**(-adaptive_bits)))
                    tier = tier.round().clamp(-adaptive_bits, adaptive_bits)
                    # Scale lr by 2^{-tier}: large grads get smaller lr
                    lr_scale = (2.0 ** (-tier))
                    # Apply per-parameter scaled lr below
                    effective_lr = lr * lr_scale

                # --- Integer counter momentum ---
                if m_bits > 0:
                    state = self.state[p]
                    if "momentum_counter" not in state:
                        state["momentum_counter"] = torch.zeros_like(p, dtype=torch.int8)

                    counter = state["momentum_counter"]

                    # Accumulate gradient sign (comparison + integer add)
                    grad_sign = torch.sign(grad).to(torch.int8)
                    counter.add_(grad_sign)

                    # Periodic decay: arithmetic right-shift (halve toward zero)
                    # On FPGA: just rewire bits, costs 0 LUTs
                    # Decay every N steps so counter can accumulate direction
                    if do_decay:
                        # Arithmetic right shift by 1: halve magnitude, preserve sign
                        # Python // rounds toward -inf, so use explicit formula
                        halved = (counter.abs() >> 1) * counter.sign().to(torch.int8)
                        counter.copy_(halved)

                    # Clamp to bounded range (comparator)
                    counter.clamp_(min=-max_counter, max=max_counter)

                    # Weight update from counter sign
                    update = torch.sign(counter.float())
                else:
                    update = torch.sign(grad)

                # --- Apply update ---
                if adaptive and isinstance(effective_lr, torch.Tensor):
                    # Per-parameter adaptive lr (still power-of-2 per element)
                    p.add_(update * (-effective_lr))
                else:
                    p.add_(update, alpha=-effective_lr)

        return loss


class EFTropicalSGD(toptim.Optimizer):
    """Experimental floating-residual, single-step error-feedback optimizer.

    With default nonadaptive settings, accumulate ``e + g * 2**-lr_shift``
    and emit at most ONE signed ``2**-lr_shift`` weight step per call when
    the threshold is reached. The residual uses the parameter's floating dtype,
    not an exact integer quotient/remainder representation. Persistent gradients
    can make it grow without bound, and zero-mean noise can cross the threshold;
    neither denoising nor asymptotic unbiasedness is guaranteed.

    Optional leakage, momentum, adaptation and weight clamping change this
    behavior. In particular a clamp may alter the applied weight motion without
    compensating the residual. This class is NOT the native MorphLM integer EF
    rule. Use the separate experimental :func:`fixed_point_ef_step` primitive
    for its explicitly checked integer contract; it is not a drop-in replacement.

    A saturating consolidation counter ``c`` (int16) grows with consistent
    directional movement — a metaplastic 'stiffness'/importance that
    ``DyadicAnchor`` reads to drive a multiply-free, Adam-free precision anchor,
    retiring the ``exp_avg_sq`` dependency of the EWC-shaped anchor.

    ``lr_shift`` is the step resolution (``step = 2^-lr_shift``) and is the knob
    the harness' bit-shift lr-decay increments. With ``ef=False`` this degrades to
    naked sign-SGD (the ablation baseline).

    Candidate operation inventory: power-of-two scale, sign, compare/``where``,
    subtract, integer add/clamp, and ``_arshift``. Audit the concrete eager recipe
    and any exported hardware build separately.
    """

    def __init__(self, params, lr_shift=10, ef=True, bound=0.0, c_max=63,
                 c_leak_every=0, resid_leak_shift=0,
                 adapt=False, adapt_span=4, adapt_smin=3, adapt_smax=16,
                 momentum=False, mom_bits=4):
        if not 0 <= c_max <= 32767:
            raise ValueError("c_max must fit int16")
        if not 0 <= mom_bits <= 6:
            raise ValueError("mom_bits must be in [0, 6] (int8 counter safety)")
        defaults = dict(lr_shift=lr_shift, ef=ef, bound=bound, c_max=c_max,
                        c_leak_every=c_leak_every, resid_leak_shift=resid_leak_shift,
                        adapt=adapt, adapt_span=adapt_span, adapt_smin=adapt_smin,
                        adapt_smax=adapt_smax, momentum=momentum, mom_bits=mom_bits,
                        lr=2.0 ** -lr_shift)
        super().__init__(params, defaults)
        self._step_count = 0
        self._K = adapt_smax

    def state_dict(self):
        sd = super().state_dict()
        sd["tt_step_count"] = self._step_count
        return sd

    def load_state_dict(self, state_dict):
        # Base Optimizer casts state to the (float) param dtype on load, which
        # corrupts the int16 counter; re-coerce afterwards (cf. PureTropicalSGD).
        sd = dict(state_dict)
        self._step_count = sd.pop("tt_step_count", 0)
        super().load_state_dict(sd)
        for st in self.state.values():
            for k, dt in (("c", torch.int16), ("m", torch.int8),
                          ("eref", torch.int32)):
                t = st.get(k)
                if t is not None and t.dtype != dt:
                    st[k] = t.to(dt)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._step_count += 1
        for group in self.param_groups:
            lr_shift = group["lr_shift"]
            ef, bound, c_max = group["ef"], group["bound"], group["c_max"]
            c_leak_every, rls = group["c_leak_every"], group["resid_leak_shift"]
            adapt = group["adapt"]
            span, smin, smax = group["adapt_span"], group["adapt_smin"], group["adapt_smax"]
            momentum, m_bits = group["momentum"], group["mom_bits"]
            step0 = 2.0 ** -lr_shift                          # pow2 scalar = a bit-shift
            do_leak = c_leak_every > 0 and self._step_count % c_leak_every == 0
            m_max = (1 << m_bits) - 1 if m_bits > 0 else 0
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "c" not in st:
                    st["c"] = torch.zeros_like(p, dtype=torch.int16)
                    if ef:
                        st["e"] = torch.zeros_like(p)
                    if adapt:
                        st["eref"] = torch.zeros_like(p, dtype=torch.int32)
                    if momentum:
                        st["m"] = torch.zeros_like(p, dtype=torch.int8)
                c = st["c"]

                # --- accumulated evidence (error feedback conserves magnitude) ---
                acc = (st["e"] + g * step0) if ef else g      # pow2 scale = shift

                # --- step DIRECTION (optional temporal counter momentum) ---
                if momentum:
                    m = st["m"]
                    m.add_(torch.sign(acc).to(torch.int8))    # accumulate sign evidence
                    if do_leak:
                        m.copy_((m.abs() >> 1) * m.sign().to(torch.int8))
                    m.clamp_(-m_max, m_max)
                    direction = torch.where(m != 0, m.sign().to(p.dtype),
                                            torch.sign(acc))
                else:
                    direction = torch.sign(acc)

                # --- step SIZE (optional frexp adaptive step = closed 1/sqrt(v)) ---
                if adapt:
                    _, tier = torch.frexp(acc)                # int exponent; 0 where acc==0
                    eref = st["eref"]
                    nz = tier != 0
                    eref = eref + torch.where(nz, _arshift(tier - eref, 3),
                                              torch.zeros_like(eref))   # int EMA of the tier
                    st["eref"] = eref
                    rel = (tier - eref).clamp(-span, span)    # bigger-than-usual -> bigger step
                    shift = (lr_shift - rel).clamp(smin, smax).to(torch.long)
                    step = _pow2_table(self._K, p.device, p.dtype)[shift]   # ROM gather
                else:
                    step = step0

                # --- fire threshold + apply ---
                if ef:
                    thr = step if adapt else step0
                    fire = acc.abs() >= thr                   # step only when evidence >= step
                    applied = torch.where(fire, direction * step,
                                          torch.zeros_like(acc))    # {sign|mom} x pow2 = shift
                    p.add_(applied, alpha=-1.0)               # descent along -g
                    e = acc - applied                         # conserve the remainder
                    if rls > 0:
                        e = e - e * (2.0 ** -rls)             # optional dyadic leak (bounds e)
                    st["e"] = e
                else:
                    applied = torch.where(g != 0, direction * step,
                                          torch.zeros_like(g))
                    p.add_(applied, alpha=-1.0)

                # metaplastic consolidation counter: += sign(step) where a step landed
                c.add_(torch.sign(applied).to(torch.int16))
                if do_leak:
                    c.copy_((c.abs() >> 1) * c.sign().to(torch.int16))
                c.clamp_(-c_max, c_max)

                if bound > 0:
                    p.clamp_(-bound, bound)                   # state-free anti-runaway
        return loss


class TropicalSGD(SignSGD):
    """Tropical semiring alias of :class:`SignSGD`.

    ``W_new = W + (-lr if grad > 0 else +lr if grad < 0 else 0)`` when
    ``momentum=0`` and ``weight_decay=0``.  Inherits :class:`SignSGD` directly
    without duplicating its update implementation; audit the concrete recipe
    for hardware closure boundaries.
    """
