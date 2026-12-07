"""Sign-momentum, Rprop-like, and exponent-adaptive optimizers."""
from __future__ import annotations

import torch
import torch.optim as toptim

from .sign import _arshift, _pow2_table

__all__ = [
    "TropicalLion", "TropicalAdam", "FrexpMagnitudeSGD",
    "CountAgreementSGD", "ExponentEMAAdam", "PerLayerStepSGD",
]


class TropicalLion(toptim.Optimizer):
    """Lion-like sign-of-momentum optimizer with integer fixed-point state.

    .. warning::
       **Measured shortcoming.** On char-LM at
       D=128/256 with tropical_ce and a tau→0 anneal, TropicalLion did NOT beat
       SignSGD and in fact *hurt* by 0.8–2.0pp, while the SignSGD→AdamW gap it
       targets failed to open (AdamW ≈ SignSGD). Sign-of-momentum appears to lag
       the annealed-to-hard tropical landscape. **Prefer :class:`SignSGD` or
       :class:`PureTropicalSGD`.** TropicalLion is kept as a reference/option; a
       definitive larger-scale (D=512, 4k+ steps, multi-seed) study is a TODO.

    Lion (Chen et al. 2023) takes the SIGN of an interpolated momentum::

        c_t     = beta1 * m_{t-1} + (1 - beta1) * g_t        # interpolate
        theta_t = theta_{t-1} - lr * (sign(c_t) + wd * theta_{t-1})
        m_t     = beta2 * m_{t-1} + (1 - beta2) * g_t        # momentum EMA

    With power-of-2 betas (``beta = 1 - 2^-b``) each EMA reduces to a shift+add,
    since ``beta*m + (1-beta)*g = m + 2^-b * (g - m)``::

        delta  = g - m
        c      = m + (delta >> beta1_bits)
        update = sign(c)                                     # in {-1, 0, +1}
        m      = m + (delta >> beta2_bits)

    so the intended fixed-point update uses comparisons, additions, and shifts.
    It adds momentum relative to SignSGD and
    than SignSGD (a real momentum, not momentum-on-sign) and recovers part of the
    SignSGD -> AdamW closure gap *without* AdamW's adaptive second moment (the
    genuinely multiply/divide part, which is NOT recovered here).

    **Silicon fidelity — the load-bearing detail.** The momentum buffer ``m`` is
    simulated in **integer fixed-point with a truncating arithmetic right shift**
    (:func:`_arshift`), NOT a float EMA. On chip ``(g - m) >> b`` floors to zero
    whenever ``|g - m| < 2^b``; a float EMA never truncates, so it would make
    momentum appear to accumulate where on chip it collapses — over-stating the
    lift. Gradients are pre-scaled into a wide integer domain by ``grad_bits`` (a
    left-shift) so the EMA stays alive on the small (+-1..+-128) integer
    gradients the perceptron/silicon path produces. Inspect
    :meth:`momentum_density` after a few steps to confirm momentum has not
    collapsed (it should be well above zero); if it has, lower ``beta2_bits`` or
    raise ``grad_bits``.

    Args:
        params (Iterable[Tensor]): parameters.
        lr_shift (int): learning rate = ``2^-lr_shift`` (bit-shift on FPGA).
            Default 9.
        beta1_bits (int): interpolation EMA shift,
            ``beta1 = 1 - 2^-beta1_bits``.
            Default 1 (beta1 = 0.5).
        beta2_bits (int): momentum EMA shift, ``beta2 = 1 - 2^-beta2_bits``.
            Default 3 (beta2 = 0.875).
        grad_bits (int): gradient pre-scale,
            ``g_int = round(grad * 2^grad_bits)``.
            Default 16. Keep it large relative to ``beta2_bits``.
        weight_decay_shift (int): decoupled weight decay ``2^-shift`` scaled by
            ``lr`` (true Lion ordering). 0 disables.
    """

    def __init__(self, params, lr_shift=9, beta1_bits=1, beta2_bits=3,
                 grad_bits=16, weight_decay_shift=0):
        if beta1_bits < 0 or beta2_bits < 0 or grad_bits < 0:
            raise ValueError("bit-shift counts must be non-negative")
        lr = 2.0 ** (-lr_shift)
        defaults = dict(lr=lr, lr_shift=lr_shift, beta1_bits=beta1_bits,
                        beta2_bits=beta2_bits, grad_bits=grad_bits,
                        weight_decay_shift=weight_decay_shift)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            b1 = group["beta1_bits"]
            b2 = group["beta2_bits"]
            gbits = group["grad_bits"]
            wd_shift = group["weight_decay_shift"]
            scale = float(1 << gbits)

            for p in group["params"]:
                if p.grad is None:
                    continue

                # Gradient -> integer fixed-point domain (left-shift pre-scale).
                g_int = torch.round(p.grad.detach() * scale).to(torch.int64)

                state = self.state[p]
                if "m_int" not in state:
                    state["m_int"] = torch.zeros_like(g_int)
                m = state["m_int"]

                delta = g_int - m
                # Interpolated momentum -> sign update (truncating arithmetic shift).
                c = m + _arshift(delta, b1)
                update = torch.sign(c.to(p.dtype))          # in {-1, 0, +1}
                # Momentum EMA, in place (truncating arithmetic shift).
                m.add_(_arshift(delta, b2))

                # Decoupled weight decay, scaled by lr (true Lion ordering).
                if wd_shift > 0:
                    p.mul_(1.0 - lr * (2.0 ** (-wd_shift)))
                p.add_(update, alpha=-lr)

        return loss

    @torch.no_grad()
    def momentum_density(self) -> float:
        """Fraction of momentum-buffer entries that are non-zero.

        A collapse diagnostic: if this is ~0 the integer EMA has truncated to
        zero (Lion degenerates to SignSGD) and you should lower ``beta2_bits`` or
        raise ``grad_bits``. Returns 0.0 before the first step.
        """
        total = nz = 0
        for group in self.param_groups:
            for p in group["params"]:
                m = self.state.get(p, {}).get("m_int")
                if m is not None:
                    nz += int((m != 0).sum())
                    total += m.numel()
        return (nz / total) if total else 0.0


class TropicalAdam(toptim.Optimizer):
    """Sign-streak, power-of-two adaptive optimizer inspired by Rprop.

    Adam's edge is a *per-parameter* learning rate from running gradient-moment
    estimates -- which need EMAs, a divide, and a sqrt (all multiplies). This
    recovers per-parameter adaptivity using only **gradient sign, comparisons, and
    power-of-two step choices**. Use ``assert_training_closed`` to audit a concrete
    eager step; physical resource use remains build-specific:

    Each parameter keeps a power-of-two step ``s_p = 2^-shift``. Per step, let
    ``g = sign(grad)``:
      * if ``g`` agrees with the previous sign for ``streak`` consecutive steps
        (the parameter is moving consistently) -> **double** the step
        (``shift -= 1``) and reset the streak -- accelerate;
      * if ``g`` flips (oscillating near a minimum) -> **halve** the step
        (``shift += 1``) and reset the streak -- decelerate;
      * otherwise hold.
    The update is the sign-gated shifted step ``p -= g * s_p`` -- a comparison plus
    a barrel-shift, no multiplier. Steps are clamped to ``[step_min, step_max]``
    (both powers of two), so ``s_p`` is always an exact power of two and every
    ``*2`` / ``*0.5`` is a bit-shift.

    Args:
        params (Iterable[Tensor]): iterable of parameters / param groups.
        step_init (float): initial per-parameter step (a power of two; default
            2^-4).
        step_min (float): smallest step (power of two; default 2^-12).
        step_max (float): largest step (power of two; default 2^-2).
        streak (int): consecutive same-sign steps before accelerating (default
            2). 1 is classic Rprop (accelerate on every agreement); larger is
            more cautious.

    Lineage: Riedmiller & Braun, *Rprop* (1993), made power-of-two (hence closed);
    the streak gate is the "sign-streak" refinement. Momentum-free by design (the
    step adaptation provides the persistence).
    """

    def __init__(self, params, step_init=2.0 ** -4, step_min=2.0 ** -12,
                 step_max=2.0 ** -2, streak=2):
        if not (0 < step_min <= step_init <= step_max):
            raise ValueError("require 0 < step_min <= step_init <= step_max")
        if streak < 1:
            raise ValueError("streak must be >= 1")
        defaults = dict(step_init=step_init, step_min=step_min, step_max=step_max,
                        streak=streak, lr=step_init)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            step_min = group["step_min"]
            step_max = group["step_max"]
            thr = group["streak"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.sign()                       # {-1,0,+1}  (comparison)
                st = self.state[p]
                if "step" not in st:
                    st["step"] = torch.full_like(p, group["step_init"])
                    st["prev"] = torch.zeros_like(p)
                    st["streak"] = torch.zeros_like(p)
                step, prev, streak = st["step"], st["prev"], st["streak"]
                zeros = torch.zeros_like(streak)

                nz = g != 0
                flip = nz & (prev != 0) & (g != prev)   # sign flipped -> oscillating
                agree = nz & (g == prev)                # same direction
                streak = torch.where(agree, streak + 1.0,
                                     torch.where(flip, zeros, streak))
                accel = streak >= thr                   # consistent for `thr` steps

                step = torch.where(flip, step * 0.5, step)    # halve  (right-shift)
                step = torch.where(accel, step * 2.0, step)   # double (left-shift)
                step = step.clamp(step_min, step_max)         # stays a power of two
                streak = torch.where(accel, zeros, streak)    # reset after accelerating

                p.add_(g * step, alpha=-1.0)            # p -= sign(grad) * 2^-shift
                st["prev"] = g
                st["step"] = step
                st["streak"] = streak

        return loss

    @torch.no_grad()
    def step_density(self) -> float:
        """Mean per-parameter step size across all params (a learning-rate gauge).

        Rises as parameters find consistent directions (accelerate) and falls as
        they oscillate (decelerate); 0.0 before the first step.
        """
        total = acc = 0.0
        for group in self.param_groups:
            for p in group["params"]:
                s = self.state.get(p, {}).get("step")
                if s is not None:
                    acc += float(s.sum())
                    total += s.numel()
        return (acc / total) if total else 0.0


class FrexpMagnitudeSGD(toptim.Optimizer):
    """Magnitude-scaled SGD using a gradient exponent and power-of-two step.

    This is a shift-oriented alternative to the non-constrained ``adaptive`` path
    in :class:`PureTropicalSGD`.

    ``shift = base_shift - (frexp_exp(grad) - e_ref)`` clamped; ``step = 2^-shift``
    (gathered from the pow2 table); ``p -= sign(grad) * step``. ``e_ref`` is a
    per-parameter integer EMA of the exponent (self-centering: a gradient larger
    than this param's recent typical magnitude takes a bigger step). Bigger gradient
    -> higher exponent -> smaller shift -> larger step. ``g==0`` -> no update.

    Candidate operation inventory: exponent read, integer subtract/clamp,
    ``_arshift`` EMA, table gather, sign, and a signed power-of-two step. Audit the
    concrete eager recipe and hardware build separately.
    """

    def __init__(self, params, base_shift=8, tier_span=4, shift_min=2, shift_max=16,
                 ema_bits=3):
        if not (0 <= shift_min <= base_shift <= shift_max):
            raise ValueError("require 0 <= shift_min <= base_shift <= shift_max")
        defaults = dict(base_shift=base_shift, tier_span=tier_span, shift_min=shift_min,
                        shift_max=shift_max, ema_bits=ema_bits, lr=2.0 ** -base_shift)
        super().__init__(params, defaults)
        self._K = shift_max

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            base, span = group["base_shift"], group["tier_span"]
            smin, smax, eb = group["shift_min"], group["shift_max"], group["ema_bits"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                _, e = torch.frexp(g)                       # int exponent; 0 where g==0
                nz = e != 0
                st = self.state[p]
                if "eref" not in st:
                    st["eref"] = e.clone()
                er = st["eref"]
                # integer EMA of the exponent (skip zero-grad params): er += (e-er)>>eb
                er += torch.where(nz, _arshift(e - er, max(eb, 0)), torch.zeros_like(er))
                tier = (e - er).clamp(-span, span)
                shift = (base - tier).clamp(smin, smax).to(torch.long)
                table = _pow2_table(self._K, p.device, p.dtype)
                step = table[shift]
                upd = torch.sign(g) * step                  # sign x pow2 = shift
                p.add_(torch.where(nz, upd, torch.zeros_like(upd)), alpha=-1.0)
                st["eref"] = er
        return loss


class CountAgreementSGD(toptim.Optimizer):
    """Magnitude-aware SGD scaled by gradient-sign agreement over a window.

    Per window of ``N`` microbatches, count (int32) how many had ``grad>0`` vs
    ``grad<0`` for each parameter. High agreement = consistent gradient = confident
    -> bigger step (and the count, pooled over the window, is a DENSE signal even
    when any single tropical gradient is sparse/argmax-gated). ``step()``:
    ``agree=max(pos,neg)``; ``net=sign(pos-neg)``; ``tier=frexp_exp(agree)`` clamped;
    ``shift=base_shift-tier``; ``p -= net * 2^-shift``.

    Usage (the harness wires this): ``reset_accum()``; per microbatch ``backward()``
    then ``accumulate()`` (reads ``sign(grad)``, zeroes ``grad``); then ``step()``.
    Do NOT divide the loss by ``N`` -- signs are scale-invariant. If ``accumulate``
    was never called it degrades gracefully to a 1-sample SignSGD off ``p.grad``.

    Candidate operation inventory: sign, integer compare/add, ``maximum``, exponent
    extraction, clamp, table gather, and a signed power-of-two step. Audit the
    concrete eager recipe and hardware build separately.
    """

    def __init__(self, params, base_shift=8, max_accel=6, shift_min=2, shift_max=16):
        defaults = dict(base_shift=base_shift, max_accel=max_accel,
                        shift_min=shift_min, shift_max=shift_max, lr=2.0 ** -base_shift)
        super().__init__(params, defaults)
        self._K = shift_max

    @torch.no_grad()
    def reset_accum(self):
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                if "pos" in st:
                    st["pos"].zero_()
                    st["neg"].zero_()

    @torch.no_grad()
    def accumulate(self):
        """Read this microbatch's gradient signs into the counters, then zero grad."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "pos" not in st:
                    st["pos"] = torch.zeros_like(p, dtype=torch.int32)
                    st["neg"] = torch.zeros_like(p, dtype=torch.int32)
                s = torch.sign(p.grad)
                st["pos"] += (s > 0).to(torch.int32)
                st["neg"] += (s < 0).to(torch.int32)
                p.grad.zero_()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            base, ma = group["base_shift"], group["max_accel"]
            smin, smax = group["shift_min"], group["shift_max"]
            for p in group["params"]:
                st = self.state[p]
                if "pos" in st and int(st["pos"].sum() + st["neg"].sum()) > 0:
                    pos, neg = st["pos"], st["neg"]
                elif p.grad is not None:               # graceful 1-sample fallback
                    s = torch.sign(p.grad)
                    pos = (s > 0).to(torch.int32)
                    neg = (s < 0).to(torch.int32)
                else:
                    continue
                agree = torch.maximum(pos, neg)
                net = torch.sign((pos - neg).to(p.dtype))
                _, ec = torch.frexp(agree.to(p.dtype))      # tier grows with agreement
                tier = ec.clamp(0, ma)
                shift = (base - tier).clamp(smin, smax).to(torch.long)
                table = _pow2_table(self._K, p.device, p.dtype)
                step = table[shift]
                p.add_(net * step, alpha=-1.0)              # sign x pow2 = shift
                if "pos" in st:
                    st["pos"].zero_()
                    st["neg"].zero_()
        return loss


class ExponentEMAAdam(toptim.Optimizer):
    """Integer-counter momentum with an EMA of the gradient exponent.

    This is an experimental shift-oriented analogue of Adam-style adaptation.

    Second moment ``ve`` is a per-param integer EMA of ``frexp_exp(grad)``; a higher
    ``ve`` (consistently larger gradients) -> larger ``shift`` -> SMALLER step (the
    ``1/sqrt(v)`` analogue). First moment is the int8 sign counter from
    ``PureTropicalSGD`` (sign-accumulate + periodic ``>>1`` decay + clamp).
    ``update = sign(counter) * 2^-shift``.

    The reference exponent self-centers on each param's INITIAL gradient exponent
    (``shift == base_shift`` at step 1); ``shift = base + (ve - e0).clamp(+-span)``,
    so the step only adapts as gradients grow/shrink RELATIVE to their own start --
    a fixed ``base_exp`` cannot know each tensor's gradient scale and starved the
    step (e.g. exponent-3 grads under ``base_exp=-7`` -> a 2^-12 micro-step). Pass an
    explicit ``base_exp`` to override the per-param auto-centering.

    Candidate operation inventory: exponent extraction, ``_arshift`` EMA, integer
    compare/clamp, table gather, counter momentum, and a signed power-of-two step.
    Audit the full recipe and build; this variant is hyperparameter-sensitive.
    """

    def __init__(self, params, base_shift=8, base_exp=None, v_bits=3, span=4,
                 momentum_bits=4, decay_every=8, shift_min=2, shift_max=16):
        if not 0 <= momentum_bits <= 6:
            raise ValueError("momentum_bits must be in [0, 6] (int8 counter safety)")
        defaults = dict(base_shift=base_shift, base_exp=base_exp, v_bits=v_bits,
                        span=span, momentum_bits=momentum_bits, decay_every=decay_every,
                        shift_min=shift_min, shift_max=shift_max, lr=2.0 ** -base_shift)
        super().__init__(params, defaults)
        self._K = shift_max
        self._step_count = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._step_count += 1
        for group in self.param_groups:
            base, be, vb, span = group["base_shift"], group["base_exp"], group["v_bits"], group["span"]
            mbits, decay_every = group["momentum_bits"], group["decay_every"]
            smin, smax = group["shift_min"], group["shift_max"]
            maxc = (1 << mbits) - 1 if mbits > 0 else 0
            do_decay = decay_every > 0 and self._step_count % decay_every == 0
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                _, e = torch.frexp(g)
                nz = e != 0
                st = self.state[p]
                if "ve" not in st:
                    st["ve"] = e.clone()
                    # self-center on this tensor's own initial exponent unless an
                    # explicit base_exp was supplied (frozen int reference).
                    st["e0"] = (torch.full_like(e, int(be)) if be is not None
                                else e.clone())
                    st["counter"] = torch.zeros_like(p, dtype=torch.int8)
                ve, e0, counter = st["ve"], st["e0"], st["counter"]
                ve += torch.where(nz, _arshift(e - ve, max(vb, 0)), torch.zeros_like(ve))
                tier = (ve - e0).clamp(-span, span)
                shift = (base + tier).clamp(smin, smax).to(torch.long)
                step = _pow2_table(self._K, p.device, p.dtype)[shift]
                # first moment: int8 counter momentum (closed)
                counter += torch.sign(g).to(torch.int8)
                if do_decay and mbits > 0:
                    counter.copy_((counter.abs() >> 1) * counter.sign().to(torch.int8))
                if mbits > 0:
                    counter.clamp_(-maxc, maxc)
                upd = torch.sign(counter.to(p.dtype)) * step
                p.add_(upd, alpha=-1.0)
                st["ve"] = ve
        return loss


class PerLayerStepSGD(toptim.Optimizer):
    """Per-layer adaptive SGD with one power-of-two step per parameter
    TENSOR, adapted by the layer-aggregated gradient direction (Rprop hysteresis on
    a scalar shift). Robust to the sparse tropical gradient -- the per-tensor
    aggregate is dense even when individual params rarely win an argmax.

    Per tensor: ``net=sign(grad).sum()``, ``dir=sign(net)``; a sign flip vs the last
    step -> ``shift+=1`` (slower), ``streak`` consecutive agreements -> ``shift-=1``
    (faster), clamped. Update keeps per-element direction with the shared scale:
    ``p -= sign(grad) * 2^-shift``.

    Candidate operation inventory: sign/sum/compare, integer shift adjustment,
    table gather, and a signed power-of-two step. Audit the full recipe and build.
    """

    def __init__(self, params, base_shift=8, streak=2, shift_min=2, shift_max=16):
        if streak < 1:
            raise ValueError("streak must be >= 1")
        defaults = dict(base_shift=base_shift, streak=streak, shift_min=shift_min,
                        shift_max=shift_max, lr=2.0 ** -base_shift)
        super().__init__(params, defaults)
        self._K = shift_max

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            base, thr = group["base_shift"], group["streak"]
            smin, smax = group["shift_min"], group["shift_max"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "shift" not in st:
                    st["shift"] = torch.tensor(float(base), device=p.device)
                    st["prev"] = torch.zeros((), device=p.device)
                    st["streak"] = torch.zeros((), device=p.device)
                shift, prev, streak = st["shift"], st["prev"], st["streak"]
                layerdir = torch.sign(torch.sign(g).sum())          # scalar {-1,0,1}
                nz = layerdir != 0
                flip = nz & (prev != 0) & (layerdir != prev)
                agree = nz & (layerdir == prev)
                streak = torch.where(agree, streak + 1.0,
                                     torch.where(flip, torch.zeros_like(streak), streak))
                accel = streak >= thr
                shift = torch.where(flip, shift + 1.0,
                                    torch.where(accel, shift - 1.0, shift)).clamp(smin, smax)
                streak = torch.where(accel, torch.zeros_like(streak), streak)
                table = _pow2_table(self._K, p.device, p.dtype)
                # A 0-D tensor in Python indexing extracts a host scalar. Keep
                # the lookup on-device and visible to the closure auditor.
                step = torch.index_select(table, 0, shift.to(torch.long).reshape(1)).squeeze(0)
                p.add_(torch.sign(g) * step, alpha=-1.0)
                st["shift"], st["prev"], st["streak"] = shift, layerdir, streak
        return loss
