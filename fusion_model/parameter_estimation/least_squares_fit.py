"""
Least-squares local fit (trust-region reflective) for the calibration and profile costs
=====================================================================================

Alternative to L-BFGS-B for ill-conditioned problems: scipy.optimize.least_squares
(method='trf', a bounded Gauss-Newton / Levenberg-Marquardt type solver) works on the
residual vector and its Jacobian, and typically needs tens instead of hundreds of
iterations in narrow valleys of the cost.

* Any aggregation of the per-data-type sums of squares SSR_k (cost_sum_and_geometric_mean,
  GaussianNeg2LogLik, GeometricMeanNeg2LogLik, ...) is handled by iterative reweighting:
  at a stationary point of f(SSR_1, ..., SSR_K), sum_k df/dSSR_k * grad SSR_k = 0, i.e. it is
  a stationary point of the weighted sum of squares sum_k w_k SSR_k with w_k = df/dSSR_k.
  The weights are recomputed after every least-squares solve until the cost no longer
  decreases (usually 2-4 outer iterations). The weights are obtained numerically from
  calibr_setup['aggregation_func'], so no special case per aggregation is needed.
* The free parameters are mapped to [0, 1] (bound-scaled); with log_scale='auto' every
  parameter with 0 < lower bound and upper/lower >= 100 (k_ij, mu, S) is mapped on a
  log10 scale. Fixed parameters (lower == upper) and fixed_indices stay at their value.
* Jacobian by forward differences, evaluated in n_jobs processes. The x0 of different
  experiments only change the residuals of their own experiment, so the x0 of all
  experiments for one species are perturbed together: n_cl instead of n_cl * n_exps
  model evaluations for the x0 block (group_x0=True).
"""
import os
import signal
import time

import numpy as np
from scipy.optimize import least_squares

from .optimization import die_with_parent
from .cost_function import cost_withS, residuals_withS, TotalCostFromResiduals, cost_direct, residuals_direct

RESIDUAL_FUNCS = {cost_withS: residuals_withS,   # cost function -> matching residual function
                  cost_direct: residuals_direct}
PENALTY_RESIDUAL = 1e3  # residual value used when the ODE solve fails


def residual_func_for(cost_func, residual_func=None):
    """Residual function belonging to cost_func (or the one passed explicitly)."""
    if residual_func is not None:
        return residual_func
    try:
        return RESIDUAL_FUNCS[cost_func]
    except (KeyError, TypeError):
        raise ValueError(f"No residual function known for {getattr(cost_func, '__name__', cost_func)}; "
                         f"pass residual_func=... (signed residuals, see cost_function.residuals_withS).")


# ----------------------------------------------------------------------
# Residual evaluation (serial or in a process pool), with a time limit
# ----------------------------------------------------------------------
_REVAL = {}


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def _reval_init(residual_func, calibr_setup, jac_spasity, timeout, die=True):
    if die:
        die_with_parent()
    _REVAL.update(residual_func=residual_func, calibr_setup=calibr_setup, jac_spasity=jac_spasity,
                  timeout=timeout)


def _reval_one(x):
    """(residual arrays, owner arrays) or None if the solve failed / timed out."""
    timeout = _REVAL["timeout"]
    use_alarm = bool(timeout) and hasattr(signal, "SIGALRM")
    old = None
    try:
        if use_alarm:
            old = signal.signal(signal.SIGALRM, _alarm)
            signal.setitimer(signal.ITIMER_REAL, float(timeout))
        res, owner = _REVAL["residual_func"](x, _REVAL["calibr_setup"], _REVAL["jac_spasity"])
        if not all(np.all(np.isfinite(r)) for r in res):
            res = [np.where(np.isfinite(r), r, PENALTY_RESIDUAL) for r in res]
        return res, owner
    except Exception:  # includes _Timeout
        return None
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)


class ResidualEvaluator:
    """Evaluates residual_func for a list of full parameter vectors (pool if n_jobs > 1)."""
    def __init__(self, residual_func, calibr_setup, jac_spasity=None, n_jobs=1, timeout=None):
        import multiprocessing as mp
        self.n_jobs = int(n_jobs) if n_jobs and n_jobs > 0 else (os.cpu_count() or 1)
        self.args = (residual_func, calibr_setup, jac_spasity, timeout)
        self.pool = None
        if self.n_jobs > 1:
            self.pool = mp.Pool(processes=self.n_jobs, initializer=_reval_init, initargs=self.args)
        _reval_init(*self.args, die=False)

    def __call__(self, xs):
        if self.pool is not None and len(xs) > 1:
            return self.pool.map(_reval_one, xs, chunksize=1)
        return [_reval_one(x) for x in xs]

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        if exc_type is not None and self.pool is not None:
            self.pool.terminate()
            self.pool = None
        self.close()


# ----------------------------------------------------------------------
# Parameter transformation to [0, 1] (log10 for wide positive ranges)
# ----------------------------------------------------------------------
class _Transform:
    def __init__(self, lo, hi, log_scale="auto"):
        self.lo, self.hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
        if log_scale == "auto":
            self.log = (self.lo > 0) & (self.hi / np.where(self.lo > 0, self.lo, 1.) >= 100.)
        elif log_scale:
            self.log = np.asarray(log_scale, dtype=bool)
        else:
            self.log = np.zeros(len(self.lo), dtype=bool)
        self.tlo = np.where(self.log, np.log10(np.where(self.log, self.lo, 1.)), self.lo)
        self.thi = np.where(self.log, np.log10(np.where(self.log, self.hi, 1.)), self.hi)

    def to_u(self, z):
        z = np.clip(np.asarray(z, dtype=float), self.lo, self.hi)
        t = np.where(self.log, np.log10(np.where(self.log, z, 1.)), z)
        return np.clip((t - self.tlo) / (self.thi - self.tlo), 0., 1.)

    def to_z(self, u):
        t = self.tlo + np.clip(u, 0., 1.) * (self.thi - self.tlo)
        return np.clip(np.where(self.log, 10. ** t, t), self.lo, self.hi)

    def dz_du(self, u):
        """Derivative of to_z (per parameter)."""
        z = self.to_z(u)
        return np.where(self.log, z * np.log(10.), 1.) * (self.thi - self.tlo)


# ----------------------------------------------------------------------
# Weights of the reweighted least-squares problem
# ----------------------------------------------------------------------
def aggregation_weights(aggregation_func, residuals, rel_eps=1e-6, abs_eps=1e-6):
    """(cost, w_k = d cost / d SSR_k) of aggregation_func for the squared residuals.
    Forward difference with the step max(rel_eps * SSR_k, abs_eps) on SSR_k. The absolute floor matters for groups whose
    SSR is (almost) 0, e.g. the s_max penalty once max S = 1: a purely relative step (SSR 1e-15 -> step 1e-21) changes
    the cost by less than its rounding error, the weight came out as 0 and the next least-squares solve ignored the
    penalty (bug until 7 Dec 2026: the S scale drifted, the cost rose and the reweighting stopped after 2 steps)."""
    sq = [np.asarray(r, dtype=float) ** 2 for r in residuals]
    f0 = float(aggregation_func(sq))
    exact = getattr(aggregation_func, 'ssr_weights', None)   # exact formula of the objective (e.g. n_k / SSR_k)
    if callable(exact):
        w = exact(sq)
        if w is not None:
            w = np.array(list(w) + [0.] * (len(sq) - len(w)), dtype=float)
            if np.all(np.isfinite(w)) and np.all(w >= 0):
                return f0, w
    w = []
    for k in range(len(sq)):
        if len(sq[k]) == 0:
            w.append(0.)
            continue
        ssr = float(np.sum(sq[k]))
        delta = max(rel_eps * ssr, abs_eps)
        sq_k = list(sq)
        if ssr > 0:
            sq_k[k] = sq[k] * (1. + delta / ssr)
        else:
            sq_k[k] = sq[k].copy()
            sq_k[k][0] += delta
        w.append((float(aggregation_func(sq_k)) - f0) / delta)
    w = np.array(w)
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError(f"aggregation weights {w} not positive: the aggregation is not increasing in the "
                         f"sums of squares, least_squares cannot be used for it.")
    return f0, w


# ----------------------------------------------------------------------
# The fit
# ----------------------------------------------------------------------
class StopFit(Exception):
    """Raised by the stop_check of least_squares_fit to end a fit early (the best point so far is kept)."""


def least_squares_fit(cost_func, x_start, free_idx, calibr_setup, residual_func=None, jac_spasity=None,
                      n_jobs=1, evaluator=None, log_scale="auto", group_x0=True, maxiter=200, max_outer=8,
                      outer_rtol=1e-9, ftol=1e-12, xtol=1e-12, gtol=1e-10, fd_step=1e-7, solve_timeout=None,
                      label=None, print_every=10, history=None, backend="numpy", stop_check=None,
                      conc_start=None, conc_out=None):
    """
    Minimize calibr_setup['aggregation_func'] of the residuals over the parameters free_idx
    (all others held at x_start) with scipy.optimize.least_squares (trf) and reweighting.

    cost_func      : cost function whose residuals are fitted (fm.pest.cost_withS); only used to
                     find the residual function (residual_func=None) and for the final check.
    maxiter        : max. residual evaluations per least-squares solve (scipy's max_nfev; the
                     Jacobian evaluations are not counted)
    max_outer      : max. number of reweighting steps
    n_jobs         : processes for the finite-difference Jacobian (ignored if evaluator is given)
    history        : list; (full parameter vector, cost) is appended at every Jacobian evaluation
    backend        : 'numpy' (finite-difference Jacobian, n_jobs processes) or 'jax' (exact Jacobian by
                     automatic differentiation, jax_backend.JaxCost; n_jobs and evaluator are not used)
    stop_check     : callable without arguments, checked after every Jacobian; if it returns a reason
                     (str), the fit stops and returns the best point so far (success False)
    conc_start     : estimated Dirichlet-multinomial concentrations (backend 'jax'): {'ngs': A0, 'maldi': A_M0} (None
                     entries: not estimated). A starts at A0 and is set to its maximum-likelihood value for the current
                     model after every reweighting step (dm_concentration_mle). The costs (returned, compared, history)
                     are then the full -2 log L, i.e. the aggregation of the deviances plus the A-dependent constant
                     (dm_offset), so that points with different A are comparable. calibr_setup['ngs_dm'] / ['maldi_dm']
                     hold the current A during the fit and the A of the returned point at the end.
    conc_out       : dict, filled with the concentrations of the returned point ({'ngs': A, ...}) and 'offset'.
    Returns (cost, full parameter vector, success, number of Jacobian evaluations).
    """
    residual_func = residual_func_for(cost_func, residual_func)
    # cost as a function of the residual groups (incl. the optional s_max penalty group of residuals_withS)
    agg = (TotalCostFromResiduals(calibr_setup) if residual_func is residuals_withS
           else calibr_setup["aggregation_func"])
    x_start = np.array(x_start, dtype=float)
    free_idx = np.asarray(free_idx, dtype=int)
    bnds = calibr_setup["param_bnds"]
    lo = np.array([bnds[j][0] for j in free_idx], dtype=float)
    hi = np.array([bnds[j][1] for j in free_idx], dtype=float)
    tr = _Transform(lo, hi, log_scale)
    tag = label or "least_squares"
    t0 = time.time()

    import multiprocessing as mp
    if mp.current_process().daemon:  # inside a pool worker: no nested pool
        n_jobs = 1
    jc = None
    if backend == "jax":
        from .jax_backend import jax_cost_for
        jc = jax_cost_for(calibr_setup)
        evaluator = lambda xs: [([np.where(np.isfinite(r), r, PENALTY_RESIDUAL) for r in jc.residuals(x)], None)  # noqa: E731
                                for x in xs]
    elif backend != "numpy":
        raise ValueError("backend must be 'numpy' or 'jax'")
    kinds = [k for k, v in (conc_start or {}).items() if v is not None]
    if kinds:
        if jc is None:
            raise ValueError("conc_start (estimated A) needs backend='jax'")
        for k in kinds:
            _check_conc_kind(calibr_setup, k)
            key = _CONC_KEY[k]
            calibr_setup[key] = (calibr_setup[key][0], float(conc_start[k]))
        jc.set_concentration(**{k: float(conc_start[k]) for k in kinds})
    own_eval = evaluator is None
    ev = evaluator if evaluator is not None else ResidualEvaluator(residual_func, calibr_setup, jac_spasity,
                                                                   n_jobs=n_jobs, timeout=solve_timeout)
    try:
        def full(u):
            x = x_start.copy()
            x[free_idx] = tr.to_z(u)
            return x

        base = ev([x_start])[0]
        if base is None:
            raise RuntimeError("model evaluation at the start point failed")
        n_rows = [len(r) for r in base[0]]
        owners = None if base[1] is None else np.concatenate(base[1])

        # Jacobian column groups: x0 of the same species in different experiments together
        groups = [[c] for c in range(len(free_idx))]
        if group_x0 and "n_cl" in calibr_setup and "exps" in calibr_setup:
            n_cl, n_exps = int(calibr_setup["n_cl"]), len(calibr_setup["exps"])
            by_species = {}
            singles = []
            for c, j in enumerate(free_idx):
                if j < n_cl * n_exps:
                    by_species.setdefault(j % n_cl, []).append(c)
                else:
                    singles.append([c])
            groups = list(by_species.values()) + singles
            col_owner = {c: (free_idx[c] // n_cl if free_idx[c] < n_cl * n_exps else None)
                         for c in range(len(free_idx))}
        else:
            col_owner = {c: None for c in range(len(free_idx))}

        state = {"w": None, "cache_u": None, "cache_r": None, "njev": 0, "best": (np.inf, x_start.copy()),
                 "off": dm_offset(jc, x_start, kinds) if kinds else 0.,
                 "conc": {k: float(conc_start[k]) for k in kinds}}
        state["best_conc"] = dict(state["conc"])

        def set_best(c, x):
            state["best"] = (c, x)
            state["best_conc"] = dict(state["conc"])

        def raw(u):
            if state["cache_u"] is not None and np.array_equal(u, state["cache_u"]):
                return state["cache_r"]
            out = ev([full(u)])[0]
            r = None if out is None else out[0]
            state["cache_u"], state["cache_r"] = np.array(u, copy=True), r
            return r

        def weighted(r_list):
            if r_list is None:
                return np.full(sum(n_rows), PENALTY_RESIDUAL)
            return np.concatenate([np.sqrt(wk) * r for wk, r in zip(state["w"], r_list)])

        def fun(u):
            return weighted(raw(u))

        def jac(u):
            r0 = raw(u)
            if jc is not None:  # exact Jacobian (JAX): d r / d x  *  d x / d u, rows weighted
                J = jc.residual_jacobian(full(u))[:, free_idx] * tr.dz_du(u)[None, :]
                J = np.where(np.isfinite(J), J, 0.)
                J = J * np.repeat(np.sqrt(state["w"]), n_rows)[:, None]
                return _jac_bookkeeping(u, r0, J)
            f0 = weighted(r0)
            pts, steps = [], []
            for g in groups:
                h = np.zeros(len(u))
                step = fd_step if np.all(u[g] + fd_step <= 1.) else -fd_step
                h[g] = step
                pts.append(full(u + h))
                steps.append(step)
            outs = ev(pts)
            J = np.zeros((len(f0), len(u)))
            for g, step, out in zip(groups, steps, outs):
                d = (weighted(None if out is None else out[0]) - f0) / step
                if len(g) == 1:
                    J[:, g[0]] = d
                else:
                    for c in g:
                        rows = owners == col_owner[c]
                        J[rows, c] = d[rows]
            return _jac_bookkeeping(u, r0, J)

        def _jac_bookkeeping(u, r0, J):
            state["njev"] += 1
            if r0 is not None:
                c_now = float(agg([r ** 2 for r in r0])) + state["off"]
                x_now = full(u)
                if history is not None:
                    history.append((x_now, c_now))
                if c_now < state["best"][0]:
                    set_best(c_now, x_now)
                if print_every and state["njev"] % print_every == 0:
                    print(f"    {tag}: Jacobian {state['njev']}, cost = {c_now:.10g}, "
                          f"{time.time() - t0:.0f} s", flush=True)
            reason = stop_check() if stop_check is not None else None
            if reason:
                raise StopFit(reason)
            return J

        u = tr.to_u(x_start[free_idx])
        r_list = base[0]
        cost, success = np.inf, False
        try:
            for it in range(max_outer):
                if r_list is None:
                    break
                c_cur, w = aggregation_weights(agg, r_list)
                c_cur += state["off"]
                state["w"] = w / np.max(w)  # only the ratios matter
                if c_cur < state["best"][0]:
                    set_best(c_cur, full(u))
                sol = least_squares(fun, u, jac=jac, bounds=(0., 1.), method="trf", x_scale="jac",
                                    ftol=ftol, xtol=xtol, gtol=gtol, max_nfev=maxiter)
                r_new = raw(sol.x)
                c_new = np.inf if r_new is None else float(agg([r ** 2 for r in r_new])) + state["off"]
                if print_every:
                    print(f"    {tag}: reweighting step {it + 1}: cost {c_cur:.10g} -> {c_new:.10g} "
                          f"({sol.nfev} evaluations, {state['njev']} Jacobians so far; {sol.message})", flush=True)
                success = bool(sol.success)
                if c_new > c_cur + 1e-9 * max(1., abs(c_cur)):
                    # each step minimizes an upper bound of the cost (weights from the current point), so the cost can
                    # only fall; a rise means wrong weights (e.g. the s_max penalty bug before 7 Dec 2026) or a failed solve
                    print(f"    {tag}: WARNING: reweighting step {it + 1} raised the cost {c_cur:.10g} -> {c_new:.10g} "
                          f"(weights {np.array2string(np.asarray(w), precision=4)}); reweighting stopped, best point kept",
                          flush=True)
                    state["n_cost_rise"] = state.get("n_cost_rise", 0) + 1
                if not c_new < c_cur:
                    break
                u, r_list = sol.x, r_new
                if c_new < state["best"][0]:
                    set_best(c_new, full(u))
                conc_moved = False
                if kinds:   # A step: maximum-likelihood A for the current model (lowers the full -2 log L)
                    x_now = full(u)
                    old = dict(state["conc"])
                    new = conc_mle(jc, x_now, kinds)
                    for k in kinds:
                        calibr_setup[_CONC_KEY[k]] = (calibr_setup[_CONC_KEY[k]][0], new[k])
                    jc.set_concentration(**new)
                    state["conc"] = new
                    state["off"] = dm_offset(jc, x_now, kinds)
                    state["cache_u"] = None
                    r_list = raw(u)
                    c_a = np.inf if r_list is None else float(agg([r ** 2 for r in r_list])) + state["off"]
                    # A counts as moved if its step lowered the cost noticeably (the A optimizer itself is only
                    # accurate to ~1e-4 in log10 A, so a criterion on A would never settle)
                    conc_moved = r_list is not None and (c_new - c_a) > outer_rtol * max(1., abs(c_a))
                    if print_every:
                        print(f"    {tag}: A step {it + 1}: " + ", ".join(f"{k} {old[k]:.6g} -> {new[k]:.6g}" for k in kinds)
                              + f", cost {c_new:.10g} -> {c_a:.10g}", flush=True)
                    if r_list is None:
                        break
                    c_new = c_a
                    if c_new < state["best"][0]:
                        set_best(c_new, x_now)
                if abs(c_cur - c_new) <= outer_rtol * max(1., abs(c_new)) and not conc_moved:
                    break
        except StopFit as e:
            success = False
            print(f"    {tag}: stopped ({e}) after {state['njev']} Jacobians, best cost {state['best'][0]:.10g}",
                  flush=True)
        cost, x_best = state["best"]
        if kinds:   # the setup and the cost function hold the A of the returned point
            for k in kinds:
                calibr_setup[_CONC_KEY[k]] = (calibr_setup[_CONC_KEY[k]][0], state["best_conc"][k])
            jc.set_concentration(**state["best_conc"])
            if conc_out is not None:
                conc_out.update(state["best_conc"])
                conc_out["offset"] = dm_offset(jc, x_best, kinds)
    finally:
        if own_eval and hasattr(ev, "close"):
            ev.close()
    return float(cost), x_best, success, state["njev"]


def latin_hypercube_starts(param_bnds, n_starts, seed=0, log_scale="auto", fixed_values=None):
    """n_starts full parameter vectors, Latin hypercube over the free parameters (log10 where
    log_scale applies, as in least_squares_fit); fixed parameters at lower bound or fixed_values."""
    lo = np.array([b[0] for b in param_bnds], dtype=float)
    hi = np.array([b[1] for b in param_bnds], dtype=float)
    free = np.where(hi > lo)[0]
    tr = _Transform(lo[free], hi[free], log_scale)
    rng = np.random.default_rng(seed)
    n = int(n_starts)
    u = (np.argsort(rng.random((n, len(free))), axis=0) + rng.random((n, len(free)))) / n
    base = lo.copy() if fixed_values is None else np.array(fixed_values, dtype=float)
    starts = []
    for k in range(n):
        x = base.copy()
        x[free] = tr.to_z(u[k])
        starts.append(x)
    return starts


# --- estimated Dirichlet-multinomial concentrations (conc_start) ---------------------------------------------------
_CONC_KEY = {"ngs": "ngs_dm", "maldi": "maldi_dm"}


def _check_conc_kind(calibr_setup, kind):
    """The data type must have a Dirichlet-multinomial likelihood and enter the objective linearly (no profiled scale
    factor): then the full -2 log L is the aggregation plus a constant in the model parameters (dm_offset)."""
    if kind not in _CONC_KEY:
        raise ValueError(f"unknown concentration {kind!r} (ngs or maldi)")
    dm = calibr_setup.get(_CONC_KEY[kind])
    if dm is None or not isinstance(dm, (tuple, list)) or len(dm) != 2:
        raise ValueError(f"estimating A of {kind} needs calibr_setup[{_CONC_KEY[kind]!r}] = (N, A)")
    agg = calibr_setup.get("aggregation_func")
    agg = getattr(agg, "aggregation_func", agg)
    i = 0 if kind == "ngs" else 1
    if not bool(getattr(agg, "is_deviance", (False, False, False))[i]):
        raise ValueError(f"estimating A of {kind}: the objective must have {kind} as deviance")
    fixed = getattr(agg, "fixed_scale", None)
    if fixed is not None and not bool(fixed[i]):
        raise ValueError(f"estimating A of {kind}: {kind} must not have a profiled scale factor (fixed_scale)")


def _conc_data(jc, kind):
    """(counts with NaN where not measured, index of the data type, N) of a Dirichlet-multinomial data type."""
    if kind == "ngs":
        return np.where(jc.masks[0], jc.ngs_k, np.nan), 0, jc.ngs_dm[0]
    return np.where(jc.masks[1], jc.maldi_k, np.nan), 1, jc.maldi_dm[0]


def conc_mle(jc, x, kinds, bounds=(1e-1, 1e7)):
    """Maximum-likelihood concentrations {kind: A} for the model at the full parameter vector x. The bounded 1-D
    optimizer is compared with the current A of jc and the upper bound, and the best of the three is kept: where the
    likelihood is flat in A (multinomial data, A -> infinity) the optimizer alone returns an arbitrary A and could
    raise the cost slightly; this way an A step never increases the cost."""
    from .cost_function import dm_concentration_mle, dm_neg2loglik
    models = jc.models(x)
    out = {}
    for k in kinds:
        counts, i, n = _conc_data(jc, k)
        a_opt, f_opt = dm_concentration_mle(counts, models[i], n, bounds=bounds)
        cands = [(f_opt, float(a_opt))]
        for a in (jc.concentration(k), bounds[1]):
            if a is not None:
                cands.append((dm_neg2loglik(counts, models[i], n, float(a)), float(a)))
        out[k] = min(cands)[1]
    return out


def _dm_reference(counts, n, a_ref=1e7):
    """Constant of the data only: -2 log L of the observed shares at A = a_ref (dm_offset subtracts it, so that the
    costs keep their usual size; the relative tolerances of the fits are relative to the cost)."""
    from .cost_function import dm_neg2loglik
    tot = np.nansum(counts, axis=-2, keepdims=True)
    shares = np.where(np.isfinite(counts), counts, 0.) / np.where(tot > 0, tot, 1.)
    return dm_neg2loglik(counts, shares, n, a_ref)


def dm_offset(jc, x, kinds):
    """Full -2 log L minus the deviance of the Dirichlet-multinomial data types at the current A (jc), minus a constant
    of the data only (_dm_reference): constant in the model parameters at fixed A, so aggregation + dm_offset compares
    points with different A."""
    from .cost_function import dm_neg2loglik
    models, res = jc.models(x), jc.residuals(x)
    off = 0.
    for k in kinds:
        counts, i, n = _conc_data(jc, k)
        off += (dm_neg2loglik(counts, models[i], n, jc.concentration(k)) - float(np.sum(np.asarray(res[i]) ** 2))
                - _dm_reference(counts, n))
    return off


def cost_conc_profiled(param, calibr_setup, jac_spasity=None):
    """Full -2 log L at param with the estimated concentrations (calibr_setup['conc_fit']) at their maximum-likelihood
    values for this model (exact 1-D maximization each), i.e. A profiled out; same scale as the costs of
    least_squares_fit with conc_start (aggregation + dm_offset). Sets calibr_setup and the cost function to these A.
    Used by the profiles of a calibration with estimated A (calibr_setup['conc_profiled'], cost_withS_jax)."""
    from .jax_backend import jax_cost_for
    kinds = [k for k, on in (calibr_setup.get("conc_fit") or {}).items() if on]
    jc = jax_cost_for(calibr_setup)
    x = np.asarray(param, dtype=float)
    new = conc_mle(jc, x, kinds)
    for k in kinds:
        calibr_setup[_CONC_KEY[k]] = (calibr_setup[_CONC_KEY[k]][0], new[k])
    jc.set_concentration(**new)
    return float(jc.cost(x)) + dm_offset(jc, x, kinds)
