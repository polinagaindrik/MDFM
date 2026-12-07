"""
Profile likelihood for fusion_model
=================================================

Public functions:

    free_param_indices(param_bnds)
    profile_likelihood_for_param(cost_func, param_opt, param_index, calibr_setup, span, n_points,
                                 method, jac_spasity, n_jobs, per_point_workers, n_restarts, jitter_frac)
                                 -> (grid, profile_cost, profile_params)
    confidence_interval_from_profile(grid, profile_cost, cost_opt, confidence_level, dof, scale) -> (lo, hi)
    count_data_points(cost_func, param, calibr_setup, jac_spasity)
    estimate_profile_scale(cost_func, param_opt, calibr_setup, cost_opt, n_free_params, jac_spasity)
                                 -> (scale, n_data, sigma_hat2)
    run_profile_likelihood_all(cost_func, param_opt, calibr_setup, jac_spasity, span, n_points, method,
                               confidence_level, scale, n_jobs, per_point_workers, n_restarts, jitter_frac,
                               out_csv, param_names, plot, plot_path, ncols) -> (df, ci_results)
    plot_profile_likelihood(df, param_opt, cost_opt, ci_results, confidence_level, scale,
                            param_names, save_path, ncols)
    plot_profile_likelihood_from_csv(csv_path, confidence_level, scale, save_path, ncols)
    plot_profile_likelihood_individual(csv_path, confidence_level, scale, out_dir, file_prefix,
                                       file_ext, figsize)

Extra: extend_profile_likelihood(cost_func, calibr_setup, out_csv, extend, ...)
adds points to the profiles of an existing run (explicit values, up to a new end
value, or extend='auto' for every side that does not reach the threshold).
run_profile_likelihood_adaptive(cost_func, param_opt, calibr_setup, ...) does all in one call:
initial grid -> extend until the threshold is crossed -> denser points in and around the CIs.

Grid: ``n_points`` values in [p - span*|p|, p + span*|p|],
clipped to the bounds, plus the optimum itself (full bound range if p == 0).
Written with |p| so that it also works for negative parameters such as lambda_1 in [-7, -2].

How the points are computed:

* ``method="local"``: the grid is walked outward from the optimum (left and
  right separately) and every point is warm-started from the solution of its
  neighbour (Raue et al. 2009); additionally from param_opt
  (``anchor_start=True``) and from ``n_restarts - 1`` random
  jitters. The best of these local L-BFGS-B fits is kept.
* ``method="global"``: differential_evolution per grid point, with the
  neighbouring solution included in the initial population;
  ``per_point_workers`` workers inside each point.
* ``n_jobs`` parallelizes over walks, i.e. (parameter, direction) pairs; when there
  are fewer walks than n_jobs (and for the refit with ``refine=True``) it instead
  parallelizes the finite-difference gradient inside each L-BFGS-B fit.

Optional extras (keyword arguments with defaults):
  profile_indices, fixed_indices, refine, stop_factor, anchor_start,
  minimize_options, solve_timeout, resume, true_params, verbose

Objective and scale
-------------------
The chi2 threshold assumes cost = -2 log L. ``GaussianNeg2LogLik``
(``make_gaussian_neg2loglik``) gives exactly that for Gaussian noise with one
unknown variance per data type (NGS, MALDI, plate counts), profiled out analytically:

    -2 log L = sum_k n_k * log(SSR_k / n_k) + const

With this aggregation ``scale="auto"`` resolves to 1. For any other aggregation
(e.g. cost_sum_and_geometric_mean or cost_arithmetic_mean) ``scale="auto"``
uses the estimate cost_opt / n_data, which is only meaningful for a mean squared residual.
"""

import os
import json
import time
import signal
import threading
import multiprocessing as mp
from contextlib import contextmanager

import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize, differential_evolution
from scipy.stats import chi2

from .optimization import CostEvaluator, fd_fun_and_grad, die_with_parent
from .cost_function import cost_sum_and_geometric_mean

PENALTY = 1e10  # returned when the ODE solve fails / times out / gives NaN


# ----------------------------------------------------------------------
# -2 log L aggregation (alternative to cost_sum_and_geometric_mean)
# ----------------------------------------------------------------------

class GaussianNeg2LogLik:
    """
    Aggregation function for ``calibr_setup['aggregation_func']``.

    J_vect : list of squared-residual arrays, one per data type, in the order
             produced by the cost function (cost_withS: [ngs, maldi, platecount]).
    n_data : number of measured (finite) data points per data type, same order.

    Returns sum_k n_k * log(SSR_k / n_k), i.e. -2 log L up to a constant for
    Gaussian noise with an unknown, separately estimated variance per data
    type. NaN residuals (missing data) are ignored; infinite ones give PENALTY.
    n_k is counted from the data, not from the residual arrays (cost_withS
    drops exact-zero residuals), so it stays constant during the fit.
    """

    def __init__(self, n_data):
        """Store the finite-data-point count for each residual type."""
        self.n_data = [int(n) for n in n_data]

    def __call__(self, J_vect):
        """Evaluate the profiled Gaussian negative twice-log-likelihood."""
        total = 0.
        for J, n in zip(J_vect, self.n_data):
            if n == 0:
                continue
            J = np.asarray(J, dtype=float)
            if np.any(np.isinf(J)):
                return PENALTY
            ssr = np.nansum(J)  # NaN entries = missing data points
            total += n * np.log(max(ssr, 1e-300) / n)
        return total

    def ssr_weights(self, J_vect):
        """Exact weights d cost / d SSR_k for the reweighted least-squares fit (least_squares_fit): n_k / SSR_k
        (1 / scale factor), 0 for data types without data; None (numerical weights) if an SSR is 0 or not finite."""
        w = []
        for J, n in zip(J_vect, self.n_data):
            ssr = float(np.nansum(np.asarray(J, dtype=float)))
            if n == 0:
                w.append(0.)
            elif not np.isfinite(ssr) or ssr <= 0:
                return None
            else:
                w.append(n / ssr)
        return w


class MultinomialMaldiNeg2LogLik(GaussianNeg2LogLik):
    """
    -2 log L with count likelihoods for MALDI (multinomial, calibr_setup['maldi_n'], cost_function.multinomial_residuals)
    and optionally NGS (Dirichlet-multinomial, calibr_setup['ngs_dm'], cost_function.dm_residuals), the other data types
    as in GaussianNeg2LogLik:
        sum_k n_k log(SSR_k / n_k) (Gaussian data types, noise variance estimated) + sum_k D_k (count data types)
    D_k: sum of the squared deviance residuals, already -2 log L up to a constant (no variance to estimate).
    is_deviance: per data type of J_vect, default [ngs, maldi, platecount] = (False, True, False).
    """

    def __init__(self, n_data, is_deviance=(False, True, False)):
        super().__init__(n_data)
        self.is_deviance = [bool(d) for d in is_deviance]
        if len(self.is_deviance) != len(self.n_data):
            raise ValueError("is_deviance: one value per data type of n_data")

    def __call__(self, J_vect):
        total = 0.
        for J, n, dev in zip(J_vect, self.n_data, self.is_deviance):
            if n == 0:
                continue
            J = np.asarray(J, dtype=float)
            if np.any(np.isinf(J)):
                return PENALTY
            ssr = np.nansum(J)
            total += ssr if dev else n * np.log(max(ssr, 1e-300) / n)
        return total

    def ssr_weights(self, J_vect):
        """Exact weights d cost / d SSR_k: 1 for the count data types (deviance), n_k / SSR_k for the others."""
        w = GaussianNeg2LogLik.ssr_weights(self, J_vect)
        if w is None:
            # SSR 0 of a deviance type is harmless (weight 1); recompute per type
            w = []
            for J, n, dev in zip(J_vect, self.n_data, self.is_deviance):
                ssr = float(np.nansum(np.asarray(J, dtype=float)))
                if n == 0:
                    w.append(0.)
                elif dev:
                    w.append(1.)
                elif not np.isfinite(ssr) or ssr <= 0:
                    return None
                else:
                    w.append(n / ssr)
            return w
        return [1. if dev and n > 0 else wk for wk, n, dev in zip(w, self.n_data, self.is_deviance)]


def make_gaussian_neg2loglik(data_array, noise_model="absolute", maldi_n=None, ngs_dm=None, maldi_dm=None):
    """
    Build a GaussianNeg2LogLik from ``calibr_setup['data_array']``
    (= extract_observables_from_df(dfs) -> (days, [obs_platecount, obs_maldi, obs_ngs])).
    The residual order of cost_withS / squared_differences is [ngs, maldi, platecount].
    noise_model: as calibr_setup['noise_model'] ('relative': degrees of freedom of the log residuals).
    maldi_n: as calibr_setup['maldi_n'], gives a MultinomialMaldiNeg2LogLik (MALDI multinomial, N colonies per plate;
             one number, or an array of N per composition as in calibr_setup['maldi_n']).
    ngs_dm: as calibr_setup['ngs_dm'], the same with NGS Dirichlet-multinomial ((N, A): N reads, concentration A).
    maldi_dm: as calibr_setup['maldi_dm'], MALDI Dirichlet-multinomial ((N, A)) instead of the multinomial maldi_n.
    """
    from .cost_function import count_data_points_noise
    from .cost_function import count_setting_on
    maldi_counts = count_setting_on(maldi_n) or count_setting_on(maldi_dm)
    if maldi_counts or count_setting_on(ngs_dm):
        return MultinomialMaldiNeg2LogLik(count_data_points_noise(data_array, noise_model, maldi_n, ngs_dm, maldi_dm),
                                          is_deviance=(count_setting_on(ngs_dm), maldi_counts, False))
    return GaussianNeg2LogLik(count_data_points_noise(data_array, noise_model))


class ScaledCountNeg2LogLik(MultinomialMaldiNeg2LogLik):
    """
    -2 log L with one free scale (dispersion) factor per data type, profiled out:
        sum_k n_k log(SSR_k / n_k)
    for ALL data types, the count data types (MALDI multinomial, NGS Dirichlet-multinomial) included: their SSR_k is the
    deviance D_k, and D_k / n_k is the estimated dispersion phi_k (variance of the counts = phi_k x the variance of the
    count model). For the plate counts SSR_k / n_k is the variance of the log residuals, as in GaussianNeg2LogLik.
    Use it when the scatter of the count data is not known exactly (real data: picking bias, unidentified spectra,
    biological variation, model error); MultinomialMaldiNeg2LogLik assumes phi = 1 (noise fixed by N and A).
    In silico with the generating noise model the estimated phi_k = D_k / n_k should be close to 1 (scale_factors).
    n_k: degrees of freedom of the data type (count_data_points_noise: species - 1 per composition for count data).
    The residuals are still the deviance residuals of the count models (is_deviance, so the cost function computes
    them with maldi_n / ngs_dm); only the aggregation differs. Profile likelihood / AIC: two (three) parameters more
    than the known-noise likelihood, chi2 thresholds only asymptotic (quasi-likelihood).
    """

    fixed_scale = (False, False, False)   # per data type: scale fixed at 1 (default: all profiled)

    def __init__(self, n_data, is_deviance=(False, True, False), fixed_scale=None):
        """fixed_scale: per data type (order of n_data) True = no scale factor, the deviance enters as -2 log L
        (scale 1, as in MultinomialMaldiNeg2LogLik), e.g. NGS Dirichlet-multinomial with A estimated by maximum
        likelihood (a free scale factor would absorb the same overdispersion as A). Only for count data types."""
        super().__init__(n_data, is_deviance)
        self.fixed_scale = tuple(bool(v) for v in (fixed_scale or [False] * len(self.n_data)))
        if len(self.fixed_scale) != len(self.n_data):
            raise ValueError("fixed_scale: one value per data type of n_data")
        if any(f and not d for f, d in zip(self.fixed_scale, self.is_deviance)):
            raise ValueError("fixed_scale only for count data types (deviance residuals)")

    def __call__(self, J_vect):
        total = 0.
        for J, n, fix in zip(J_vect, self.n_data, self.fixed_scale):
            if n == 0:
                continue
            J = np.asarray(J, dtype=float)
            if np.any(np.isinf(J)):
                return PENALTY
            ssr = np.nansum(J)
            total += ssr if fix else n * np.log(max(ssr, 1e-300) / n)
        return total

    def ssr_weights(self, J_vect):
        """Exact weights d cost / d SSR_k = n_k / SSR_k (1 / scale factor), 1 for data types with fixed scale."""
        w = []
        for J, n, fix in zip(J_vect, self.n_data, self.fixed_scale):
            ssr = float(np.nansum(np.asarray(J, dtype=float)))
            if n == 0:
                w.append(0.)
            elif fix:
                w.append(1.)
            elif not np.isfinite(ssr) or ssr <= 0:
                return None
            else:
                w.append(n / ssr)
        return w

    def scale_factors(self, J_vect):
        """Estimated scale factor SSR_k / n_k per data type (order of J_vect), None where there are no data."""
        return [float(np.nansum(np.asarray(J, dtype=float)) / n) if n > 0 else None
                for J, n in zip(J_vect, self.n_data)]


def make_scaled_neg2loglik(data_array, noise_model="absolute", maldi_n=None, ngs_dm=None, maldi_dm=None,
                           fixed_scale=None):
    """ScaledCountNeg2LogLik from calibr_setup['data_array'], arguments as make_gaussian_neg2loglik (the count models
    maldi_n / ngs_dm / maldi_dm define the deviance residuals; at least one of them must be set).
    fixed_scale: data types [ngs, maldi, platecount] without a scale factor (see ScaledCountNeg2LogLik)."""
    from .cost_function import count_data_points_noise
    from .cost_function import count_setting_on
    maldi_counts = count_setting_on(maldi_n) or count_setting_on(maldi_dm)
    if not (maldi_counts or count_setting_on(ngs_dm)):
        raise ValueError("make_scaled_neg2loglik needs a count model (maldi_n, maldi_dm or ngs_dm); without one use "
                         "make_gaussian_neg2loglik, which already estimates one variance per data type")
    return ScaledCountNeg2LogLik(count_data_points_noise(data_array, noise_model, maldi_n, ngs_dm, maldi_dm),
                                 is_deviance=(count_setting_on(ngs_dm), maldi_counts, False), fixed_scale=fixed_scale)


def scale_factors(param, calibr_setup):
    """
    Scale factors SSR_k / n_k per data type at param, as dict {ngs, maldi, platecount} (None without data), for any
    aggregation with n_data (GaussianNeg2LogLik and its subclasses, also inside InhibitorObsNeg2LogLik). Count data types
    (deviance): estimated dispersion, close to 1 when the count model holds; plate counts: variance of the log residuals.
    Evaluated with the numpy cost function cost_withS (the residuals are recorded on the way).
    """
    from .cost_function import cost_withS
    agg = calibr_setup['aggregation_func']
    inner = getattr(agg, 'aggregation_func', agg)      # InhibitorObsNeg2LogLik wraps the data aggregation
    if not hasattr(inner, 'n_data'):
        raise ValueError(f"scale_factors needs an aggregation with n_data, got {type(inner).__name__}")
    rec = {}

    class _Recorder(type(agg)):
        def __call__(self, J_vect):
            rec['J'] = [np.asarray(J, dtype=float) for J in J_vect]
            return super().__call__(J_vect)

    recorder = copy.copy(agg)
    recorder.__class__ = _Recorder
    cost_withS(param, dict(calibr_setup, aggregation_func=recorder), None)
    J = rec['J'][:len(inner.n_data)]                   # data types first, a measured inhibitor last
    return {k: (float(np.nansum(j) / n) if n > 0 else None)
            for k, j, n in zip(('ngs', 'maldi', 'platecount'), J, inner.n_data)}


class GeometricMeanNeg2LogLik(GaussianNeg2LogLik):
    """
    -2 log L version of the calibration cost cost_sum_and_geometric_mean.

    Minimizing the geometric mean (SSR_1 * ... * SSR_K)^(1/K) is the same as minimizing
    sum_k log SSR_k, i.e. a Gaussian -2 log L in which every data type has the SAME weight.
    Returned: n_bar * sum_k log(SSR_k / n_k) with n_bar = (total data points) / K, so that
    the total weight equals the number of data points. Same optimum as the calibration
    with cost_sum_and_geometric_mean, Delta in -2 log L units (scale = 1). Compared with
    GaussianNeg2LogLik (weights n_k), data types with few points weigh more.
    """
    ssr_weights = None   # weights computed numerically (least_squares_fit.aggregation_weights)


    def __init__(self, n_data):
        """Initialize the equal-weight likelihood with counts for each data type."""
        super().__init__(n_data)
        used = [n for n in self.n_data if n > 0]
        self.n_bar = float(sum(used)) / max(len(used), 1)

    def __call__(self, J_vect):
        """Evaluate the equal-weight Gaussian negative twice-log-likelihood."""
        total = 0.
        for J, n in zip(J_vect, self.n_data):
            if n == 0:
                continue
            J = np.asarray(J, dtype=float)
            if np.any(np.isinf(J)):
                return PENALTY
            total += self.n_bar * np.log(max(np.nansum(J), 1e-300) / n)
        return total


class KnownNoiseNeg2LogLik(GaussianNeg2LogLik):
    """
    -2 log L for a KNOWN noise level (no variance estimated from the residuals):
        sum_k SSR_k / sigma_k^2      (+ constant)
    sigma: one value or one per data type [ngs, maldi, platecount], in the units of the residuals
    (noise_model='relative': standard deviation of the log residuals, e.g. 0.1 for 10 % noise).
    Use it for noise-free (or simulated 'expected') data: the variance-estimating objectives
    (GaussianNeg2LogLik, GeometricMeanNeg2LogLik) diverge to -inf when the residuals go to 0, while
    this one gives the profiles that an experiment with noise level sigma would have.
    """
    ssr_weights = None   # weights computed numerically (least_squares_fit.aggregation_weights)


    def __init__(self, n_data, sigma):
        super().__init__(n_data)
        s = np.atleast_1d(np.asarray(sigma, dtype=float))
        self.sigma = [float(v) for v in (np.repeat(s, len(self.n_data)) if len(s) == 1 else s)]
        if len(self.sigma) != len(self.n_data) or min(self.sigma) <= 0:
            raise ValueError("sigma: one positive value or one per data type [ngs, maldi, platecount]")

    def __call__(self, J_vect):
        total = 0.
        for J, n, sig in zip(J_vect, self.n_data, self.sigma):
            if n == 0:
                continue
            J = np.asarray(J, dtype=float)
            if np.any(np.isinf(J)):
                return PENALTY
            total += np.nansum(J) / sig**2
        return total


def make_known_noise_neg2loglik(data_array, sigma, noise_model="absolute"):
    """KnownNoiseNeg2LogLik from calibr_setup['data_array'] (see make_gaussian_neg2loglik)."""
    return KnownNoiseNeg2LogLik(make_gaussian_neg2loglik(data_array, noise_model).n_data, sigma)


def make_geomean_neg2loglik(data_array, noise_model="absolute"):
    """GeometricMeanNeg2LogLik from calibr_setup['data_array'] (see make_gaussian_neg2loglik)."""
    return GeometricMeanNeg2LogLik(make_gaussian_neg2loglik(data_array, noise_model).n_data)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

class _SolveTimeout(Exception):
    pass


class _BetterOptimumFound(Exception):
    """Raised when a profile point has a clearly lower cost than the reference optimum."""
    def __init__(self, x, cost, delta):
        """Store the lower-cost parameter vector and its improvement over the reference."""
        super().__init__(f"profile point lower than the optimum by Delta = {delta:.4g}")
        self.x, self.cost, self.delta = np.asarray(x, dtype=float), float(cost), float(delta)


@contextmanager
def time_limit(seconds):
    """Raises _SolveTimeout if the wrapped block runs longer than `seconds`
    (SIGALRM: Unix, main thread of a process only; no-op otherwise)."""
    usable = (seconds and seconds > 0 and hasattr(signal, "SIGALRM")
              and threading.current_thread() is threading.main_thread())
    if not usable:
        yield
        return

    def _handler(signum, frame):
        """Raise the timeout exception when the alarm expires."""
        raise _SolveTimeout(f"solve exceeded {seconds}s")

    old = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(int(np.ceil(seconds)))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _safe_cost(cost_func, x_full, calibr_setup, jac_spasity, solve_timeout):
    """Evaluate the objective with a timeout and return a penalty on failure."""
    try:
        with time_limit(solve_timeout):
            c = float(cost_func(x_full, calibr_setup, jac_spasity))
    except Exception:
        return PENALTY
    return c if np.isfinite(c) else PENALTY


class _TimedCost:
    """cost_func with the solve timeout / failure handling of _safe_cost (picklable)."""
    def __init__(self, cost_func, solve_timeout):
        """Wrap a cost function with a per-evaluation timeout."""
        self.cost_func, self.solve_timeout = cost_func, solve_timeout

    def __call__(self, x, calibr_setup, jac_spasity):
        """Evaluate the wrapped objective with timeout and failure handling."""
        return _safe_cost(self.cost_func, x, calibr_setup, jac_spasity, self.solve_timeout)


def _is_jax(minimize_options):
    """True if the fits use the JAX backend (minimize_options={'backend': 'jax', ...})."""
    return (minimize_options or {}).get("backend", "numpy") == "jax"


def _cost_for_backend(cost_func, minimize_options):
    """cost_withS -> cost_withS_jax when the fits use the JAX backend (same solver for optimum and profiles)."""
    if _is_jax(minimize_options):
        from .cost_function import cost_withS, cost_direct
        from .jax_backend import cost_withS_jax, cost_direct_jax
        if cost_func is cost_withS:
            return cost_withS_jax
        if cost_func is cost_direct:
            return cost_direct_jax
    return cost_func


def _spawn_pool(n_proc, initializer, initargs):
    """Process pool for the JAX backend: fresh ('spawn') single-threaded processes (JAX does not survive fork)."""
    return mp.get_context("spawn").Pool(processes=n_proc, initializer=_jax_init_then,
                                        initargs=(initializer, initargs))


def _jax_init_then(initializer, initargs):
    from .optimization import jax_worker_init
    jax_worker_init()
    initializer(*initargs)


def free_param_indices(param_bnds, fixed_indices=()):
    """Indices whose bounds are not fixed (lo == hi), excluding fixed_indices."""
    fixed = set(int(i) for i in (fixed_indices or ()))
    return [j for j, (lo, hi) in enumerate(param_bnds) if hi > lo and j not in fixed]


MIN_GRID_FRAC = 0.02   # smallest half-width of the initial profile grid, as a fraction of the bound range


def _build_grid(param_opt, param_index, param_bnds, span, n_points):
    """Grid around the estimate, written with |p| so that it also works for negative values. An estimate of
    (practically) zero gets the whole bound range; otherwise the half-width is span * |p|, at least MIN_GRID_FRAC of
    the bound range (an estimate just above a bound of 0, e.g. 1e-10, would otherwise give a grid of zero width)."""
    p_opt_val = float(param_opt[param_index])
    lo, hi = param_bnds[param_index]
    if hi <= lo:
        raise ValueError(f"param_index {param_index} is fixed in param_bnds ({lo}, {hi}); nothing to profile.")
    if abs(p_opt_val) <= 1e-8 * max(1., hi - lo):
        grid = np.linspace(lo, hi, n_points)
    else:
        half = max(span * abs(p_opt_val), MIN_GRID_FRAC * (hi - lo))
        grid = np.linspace(max(lo, p_opt_val - half), min(hi, p_opt_val + half), n_points)
    # make sure the optimum itself is included so profile_cost has a true minimum
    return np.sort(np.unique(np.concatenate([grid, [p_opt_val]])))


# ----------------------------------------------------------------------
# Progress reporting
# ----------------------------------------------------------------------

def _fmt_time(seconds):
    """Format a duration as hours, minutes, and seconds."""
    seconds = int(round(max(0., seconds)))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class _Progress:
    """Counter of finished profile points shared by all worker processes (elapsed time, ETA)."""
    def __init__(self, total):
        """Initialize a process-shared progress counter for the expected work."""
        self.total = int(total)
        self.count = mp.Value("i", 0)
        self.t0 = time.time()

    def add(self, n=1):
        """Increment completed work and return a progress summary with elapsed time and ETA."""
        with self.count.get_lock():
            self.count.value += n
            done = self.count.value
        elapsed = time.time() - self.t0
        eta = elapsed / done * (self.total - done) if done > 0 else float("nan")
        pct = 100. * done / self.total if self.total else 100.
        return (f"total {done}/{self.total} points ({pct:.1f}%), elapsed {_fmt_time(elapsed)}"
                + (f", ETA {_fmt_time(eta)}" if np.isfinite(eta) else ""))


def _fit_others(cost_func, x_start, opt_idx, calibr_setup, jac_spasity, *, method="local",
                extra_starts=(), n_restarts=1, jitter_frac=0.05, rng=None, per_point_workers=1,
                minimize_options=None, solve_timeout=30, evaluator=None, label=None, print_every=0):
    """
    Minimize cost_func over the entries opt_idx of the full parameter vector;
    all other entries are held at their value in x_start.
    method='local' : L-BFGS-B from x_start, from each vector in extra_starts and
                     from n_restarts - 1 random jitters of x_start; best is kept.
    method='global': differential_evolution (x_start in the initial population).
    evaluator      : CostEvaluator with a process pool -> the finite-difference gradient
                     of L-BFGS-B is evaluated in parallel (method='local').
    label, print_every : print the cost every print_every L-BFGS-B iterations (0: silent).
    Returns (best_cost, best_full_vector, success, n_iterations).
    """
    x_start = np.asarray(x_start, dtype=float)
    opt_idx = np.asarray(opt_idx, dtype=int)
    if len(opt_idx) == 0:
        return _safe_cost(cost_func, x_start, calibr_setup, jac_spasity, solve_timeout), x_start.copy(), True, 0

    bnds = [calibr_setup["param_bnds"][j] for j in opt_idx]
    lo = np.array([b[0] for b in bnds], dtype=float)
    hi = np.array([b[1] for b in bnds], dtype=float)
    rng = rng if rng is not None else np.random.default_rng()

    def f(z):
        """Expand the optimized subset into a full vector and evaluate its cost."""
        x = x_start.copy()
        x[opt_idx] = z
        return _safe_cost(cost_func, x, calibr_setup, jac_spasity, solve_timeout)

    if method == "global":
        res = differential_evolution(f, list(zip(lo, hi)), x0=np.clip(x_start[opt_idx], lo, hi),
                                     tol=1e-6, atol=1e-6, maxiter=100, popsize=15, polish=True,
                                     init="latinhypercube", updating="deferred", workers=per_point_workers)
        best_c, best_z, best_ok, nit = float(res.fun), res.x, bool(res.success), int(res.nit)
    elif method == "local" and (minimize_options or {}).get("method") == "least_squares":
        from .least_squares_fit import least_squares_fit
        o = dict(minimize_options)
        starts = [x_start] + [np.asarray(xs, dtype=float) for xs in extra_starts]
        for _ in range(max(0, int(n_restarts) - 1)):
            xj = x_start.copy()
            xj[opt_idx] = np.clip(x_start[opt_idx] + rng.normal(0., jitter_frac, size=len(opt_idx)) * (hi - lo), lo, hi)
            starts.append(xj)
        n_ls = getattr(evaluator, "n_jobs", 1) if evaluator is not None else 1
        # calibration with estimated A (build_calibr_setup: conc_profiled): A step in every fit, as in the calibration
        conc0 = ({k: float(calibr_setup[{"ngs": "ngs_dm", "maldi": "maldi_dm"}[k]][1])
                  for k, on in calibr_setup["conc_fit"].items() if on} if calibr_setup.get("conc_profiled") else None)
        best_c, best_x, best_ok, nit = np.inf, x_start.copy(), False, 0
        for r, xs in enumerate(starts):
            c, x, ok, njev = least_squares_fit(cost_func, xs, opt_idx, calibr_setup,
                                               residual_func=o.get("residual_func"), jac_spasity=jac_spasity,
                                               n_jobs=n_ls, log_scale=o.get("log_scale", "auto"),
                                               maxiter=o.get("maxiter", 200), max_outer=o.get("max_outer", 8),
                                               **{k: o[k] for k in ("ftol", "xtol", "gtol") if k in o},
                                               solve_timeout=solve_timeout, backend=o.get("backend", "numpy"),
                                               label=(label or "fit") + (f" start {r + 1}/{len(starts)}"
                                                                         if len(starts) > 1 else ""),
                                               print_every=print_every, conc_start=conc0)
            if conc0:   # the A-profiled cost of the result (the last A step may have come after the best point)
                c = _safe_cost(cost_func, x, calibr_setup, jac_spasity, solve_timeout)
            nit += njev
            if c < best_c:
                best_c, best_x, best_ok = c, x, ok
        return best_c, best_x, best_ok, nit
    elif method == "local":
        opts = {"maxiter": 300, "ftol": 1e-10, "gtol": 1e-8}
        opts.update(minimize_options or {})
        opts.pop("method", None)
        backend = opts.pop("backend", "numpy")
        # finite-difference gradients cost one evaluation per parameter; scipy's default
        # maxfun=15000 would otherwise stop large fits long before maxiter
        opts.setdefault("maxfun", 2 * (len(opt_idx) + 1) * opts["maxiter"])
        starts = [x_start[opt_idx]] + [np.asarray(xs, dtype=float)[opt_idx] for xs in extra_starts]
        for _ in range(max(0, int(n_restarts) - 1)):
            starts.append(x_start[opt_idx] + rng.normal(0., jitter_frac, size=len(opt_idx)) * (hi - lo))
        best_c, best_z, best_ok, nit = np.inf, starts[0], False, 0
        fg = None if evaluator is None else fd_fun_and_grad(evaluator, x_start, opt_idx, lo, hi)
        if backend == "jax":  # exact gradient by automatic differentiation
            from .jax_backend import jax_cost_for
            jc = jax_cost_for(calibr_setup)

            def fg(z):
                x = x_start.copy()
                x[opt_idx] = z
                c_, g_ = jc.value_and_grad(x)
                return c_, g_[opt_idx]
        t0 = time.time()
        def _make_callback(r):
            """Create an iteration callback that labels progress for one restart."""
            # scipy passes the OptimizeResult only to callbacks whose single argument is
            # named `intermediate_result`, hence the factory instead of default arguments
            it = [0]
            start_txt = f" start {r + 1}/{len(starts)}" if len(starts) > 1 else ""

            def callback(intermediate_result):
                """Print periodic progress for the current local minimization."""
                it[0] += 1
                if print_every and it[0] % print_every == 0:
                    print(f"    {label or 'fit'}{start_txt}: iteration {it[0]}, cost = {intermediate_result.fun:.8g}, "
                          f"{_fmt_time(time.time() - t0)}", flush=True)
            return callback

        for r, z0 in enumerate(starts):
            callback = _make_callback(r)

            if fg is None:
                res = minimize(f, np.clip(z0, lo, hi), method="L-BFGS-B", bounds=list(zip(lo, hi)), options=opts,
                               callback=callback)
            else:
                res = minimize(fg, np.clip(z0, lo, hi), jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                               options=opts, callback=callback)
            nit += int(res.nit)
            if res.fun < best_c:
                best_c, best_z, best_ok = float(res.fun), res.x, bool(res.success)
    else:
        raise ValueError("method must be 'local' or 'global'")

    x_best = x_start.copy()
    x_best[opt_idx] = best_z
    return best_c, x_best, best_ok, nit


def refine_optimum(cost_func, param_opt, calibr_setup, jac_spasity=None, fixed_indices=(),
                   n_restarts=1, jitter_frac=0.02, seed=0, minimize_options=None, solve_timeout=60, n_jobs=1,
                   print_every=10):
    """
    Local L-BFGS-B polish of param_opt with the *same* objective that is used
    for profiling. Needed when the profiling objective differs from the
    calibration one (GaussianNeg2LogLik vs. cost_sum_and_geometric_mean) or the
    calibration did not end exactly at a minimum; otherwise Delta becomes
    negative near the estimate.
    n_jobs > 1: the finite-difference gradient is evaluated in n_jobs processes.
    print_every: print the cost every print_every iterations (0: silent).
    """
    param_opt = np.asarray(param_opt, dtype=float)
    cost_func = _cost_for_backend(cost_func, minimize_options)
    if _is_jax(minimize_options):
        n_jobs = 1  # exact derivatives, no gradient pool needed
    opt_idx = free_param_indices(calibr_setup["param_bnds"], fixed_indices)
    c0 = _safe_cost(cost_func, param_opt, calibr_setup, jac_spasity, solve_timeout)
    maxiter = (minimize_options or {}).get("maxiter", 300)
    print(f"refine_optimum: local re-fit of {len(opt_idx)} free parameters, start cost = {c0:.8g}, "
          f"max. {maxiter} iterations "
          f"({'parallel gradient in ' + str(n_jobs) + ' processes' if n_jobs > 1 else 'serial'}) ...", flush=True)
    t0 = time.time()
    with CostEvaluator(_TimedCost(cost_func, solve_timeout), calibr_setup, jac_spasity,
                       n_jobs=n_jobs if n_jobs > 1 else 1) as ev:
        c, x, ok, nit = _fit_others(cost_func, param_opt, opt_idx, calibr_setup, jac_spasity, method="local",
                                    n_restarts=n_restarts, jitter_frac=jitter_frac, rng=np.random.default_rng(seed),
                                    minimize_options=minimize_options, solve_timeout=solve_timeout,
                                    evaluator=ev if n_jobs > 1 else None, label="refine_optimum",
                                    print_every=print_every)
    if c > c0:
        c, x = c0, param_opt
    print(f"refine_optimum: cost {c0:.8g} -> {c:.8g} (success={ok}, {nit} iterations, "
          f"{_fmt_time(time.time() - t0)})", flush=True)
    return x, c


# ----------------------------------------------------------------------
# One outward walk (one parameter, one direction) on the grid
# ----------------------------------------------------------------------

def _profile_walk(cost_func, param_opt, cost_opt, idx, direction, grid, calibr_setup, jac_spasity, cfg, rng,
                  side=None, x_init=None, extra_inits=()):
    """
    Re-optimize all other free parameters at the grid points on one side of the
    optimum, in order of increasing distance, warm-starting each point from the
    previous one. Returns a list of dicts.
    side, x_init (extend_profile_likelihood): walk over these values instead, starting
    from the full parameter vector x_init (an existing profile point) instead of param_opt.
    extra_inits: further full start vectors for the first point (e.g. the other neighbour);
    the best of all starts is kept (plus the optimum and n_restarts - 1 random jitters).
    """
    p_hat = float(param_opt[idx])
    if side is None:
        side = grid[grid > p_hat] if direction > 0 else grid[grid < p_hat][::-1]
    side = np.asarray(side, dtype=float)
    opt_idx = [j for j in cfg["free_idx"] if j != idx]
    threshold = chi2.ppf(cfg["confidence_level"], 1) * cfg["scale"]
    stop_delta = None if cfg["stop_factor"] is None else cfg["stop_factor"] * threshold

    name = cfg["param_names"][idx] if cfg.get("param_names") else f"param[{idx}]"
    tag = f"param[{idx}] {name} ({'+' if direction > 0 else '-'}{', extension' if x_init is not None else ''})"
    verbose = int(cfg["verbose"]) if cfg["verbose"] else 0
    progress = cfg.get("progress")

    x_prev = np.array(param_opt if x_init is None else x_init, dtype=float)
    rows = []
    for k, val in enumerate(side):
        t_point = time.time()
        x_start = x_prev.copy()
        x_start[idx] = val
        extra = []
        if k == 0:
            for xi in extra_inits:
                xe = np.array(xi, dtype=float)
                xe[idx] = val
                extra.append(xe)
        if cfg["anchor_start"] and (k > 0 or x_init is not None):
            x_anchor = np.array(param_opt, dtype=float)
            x_anchor[idx] = val
            extra.append(x_anchor)
        c, x_new, ok, nit = _fit_others(cost_func, x_start, opt_idx, calibr_setup, jac_spasity,
                                        method=cfg["method"], extra_starts=extra, n_restarts=cfg["n_restarts"],
                                        jitter_frac=cfg["jitter_frac"], rng=rng,
                                        per_point_workers=cfg["per_point_workers"],
                                        minimize_options=cfg["minimize_options"],
                                        solve_timeout=cfg["solve_timeout"], evaluator=cfg.get("evaluator"),
                                        label=f"{tag} point {k + 1}/{len(side)}",
                                        print_every=10 if verbose >= 2 else 0)
        dt = time.time() - t_point
        rows.append({"param_index": idx, "direction": direction, "param_value": float(val),
                     "cost": c, "success": ok, "nit": nit, "time_s": dt, "x": x_new})
        x_prev = x_new
        stop = stop_delta is not None and (c - cost_opt) > stop_delta
        # points not computed because of the early stop count as done for the overall progress
        total_txt = progress.add(1 + (len(side) - k - 1 if stop else 0)) if progress is not None else ""
        if verbose:
            print(f"  [{time.strftime('%H:%M:%S')}] {tag} point {k + 1}/{len(side)}: value = {val:.6g}, "
                  f"cost = {c:.8g}, Delta = {(c - cost_opt) / cfg['scale']:.4g}, {nit} it., {_fmt_time(dt)}"
                  f"{'' if ok else ' (not converged)'}" + (f" | {total_txt}" if total_txt else ""), flush=True)
            if stop:
                print(f"  [{time.strftime('%H:%M:%S')}] {tag}: Delta > {cfg['stop_factor']} x threshold, "
                      f"skipping the remaining {len(side) - k - 1} points of this side", flush=True)
        if stop:
            break
    return rows


# --- multiprocessing plumbing (globals set once per worker) -----------
_G = {}


def _pool_init(cost_func, param_opt, cost_opt, grids, calibr_setup, jac_spasity, cfg):
    """Initialize worker-global state and a process-specific random generator."""
    die_with_parent()
    _G.update(cost_func=cost_func, param_opt=param_opt, cost_opt=cost_opt, grids=grids,
              calibr_setup=calibr_setup, jac_spasity=jac_spasity, cfg=cfg,
              rng=np.random.default_rng(os.getpid()))


def _pool_task(task):
    """Run one parameter-profile walk in a worker process."""
    idx, direction = task[:2]
    side, x_init, extra_inits = (tuple(task[2:]) + ((),))[:3] if len(task) > 2 else (None, None, ())
    rows = _profile_walk(_G["cost_func"], _G["param_opt"], _G["cost_opt"], idx, direction, _G["grids"].get(idx),
                         _G["calibr_setup"], _G["jac_spasity"], _G["cfg"], _G["rng"], side=side, x_init=x_init,
                         extra_inits=extra_inits)
    return idx, direction, rows


def _run_walks(cost_func, param_opt, cost_opt, grids, tasks, calibr_setup, jac_spasity, cfg, n_jobs, on_done):
    """
    Parallelization:
      len(tasks) >= n_jobs : walks run in parallel, one (parameter, direction) walk per process
      len(tasks) <  n_jobs : walks run one after another, each fit evaluates its
                             finite-difference gradient in n_jobs processes (method='local')
    """
    n_jobs = n_jobs if n_jobs and n_jobs > 0 else (os.cpu_count() or 1)
    if _is_jax(cfg.get("minimize_options")):
        if n_jobs > 1 and len(tasks) > 1:
            n_proc = min(n_jobs, len(tasks))
            print(f"Running {len(tasks)} walks in {n_proc} parallel processes (JAX backend)", flush=True)
            cfg_w = dict(cfg, progress=None, evaluator=None)
            with _spawn_pool(n_proc, _pool_init, (cost_func, param_opt, cost_opt, grids, calibr_setup, jac_spasity,
                                                  cfg_w)) as pool:
                for idx, direction, rows in pool.imap_unordered(_pool_task, tasks):
                    on_done(idx, direction, rows)
            return
        rng = np.random.default_rng(0)
        for task in tasks:
            idx, direction = task[:2]
            side, x_init, extra_inits = (tuple(task[2:]) + ((),))[:3] if len(task) > 2 else (None, None, ())
            rows = _profile_walk(cost_func, param_opt, cost_opt, idx, direction, grids.get(idx), calibr_setup,
                                 jac_spasity, dict(cfg, evaluator=None), rng, side=side, x_init=x_init,
                                 extra_inits=extra_inits)
            on_done(idx, direction, rows)
        return
    if n_jobs > 1 and len(tasks) >= n_jobs:
        print(f"Running {len(tasks)} walks in {n_jobs} parallel processes", flush=True)
        with mp.Pool(processes=n_jobs, initializer=_pool_init,
                     initargs=(cost_func, param_opt, cost_opt, grids, calibr_setup, jac_spasity, cfg)) as pool:
            for idx, direction, rows in pool.imap_unordered(_pool_task, tasks):
                on_done(idx, direction, rows)
        return
    rng = np.random.default_rng(0)
    use_grad_pool = n_jobs > 1 and len(tasks) > 0 and cfg["method"] == "local"
    if use_grad_pool:
        print(f"Running {len(tasks)} walks one after another with a parallel gradient in {n_jobs} processes",
              flush=True)
    with CostEvaluator(_TimedCost(cost_func, cfg["solve_timeout"]), calibr_setup, jac_spasity,
                       n_jobs=n_jobs if use_grad_pool else 1) as ev:
        cfg_serial = dict(cfg, evaluator=ev if use_grad_pool else None)
        for task in tasks:
            idx, direction = task[:2]
            side, x_init, extra_inits = (tuple(task[2:]) + ((),))[:3] if len(task) > 2 else (None, None, ())
            rows = _profile_walk(cost_func, param_opt, cost_opt, idx, direction, grids.get(idx),
                                 calibr_setup, jac_spasity, cfg_serial, rng, side=side, x_init=x_init,
                                 extra_inits=extra_inits)
            on_done(idx, direction, rows)


def _make_cfg(param_bnds, fixed_indices, method, confidence_level, scale, per_point_workers, n_restarts,
              jitter_frac, stop_factor, anchor_start, minimize_options, solve_timeout, verbose,
              param_names=None, progress=None):
    """Collect shared optimization, profiling, and reporting settings."""
    return dict(free_idx=free_param_indices(param_bnds, fixed_indices), method=method,
                confidence_level=confidence_level, scale=float(scale), per_point_workers=per_point_workers,
                n_restarts=n_restarts, jitter_frac=jitter_frac, stop_factor=stop_factor,
                anchor_start=anchor_start, minimize_options=minimize_options,
                solve_timeout=solve_timeout, verbose=verbose, param_names=param_names, progress=progress)


def _n_points_side(grid, p_hat, direction):
    """Count grid points on the requested side of the estimated parameter."""
    return int(np.sum(grid > p_hat)) if direction > 0 else int(np.sum(grid < p_hat))


# ----------------------------------------------------------------------
# Single-parameter profile
# ----------------------------------------------------------------------

def profile_likelihood_for_param(
    cost_func,
    param_opt,
    param_index,
    calibr_setup,
    span=0.3,
    n_points=15,
    method="local",
    jac_spasity=None,
    n_jobs=1,
    per_point_workers=1,
    n_restarts=1,
    jitter_frac=0.05,
    fixed_indices=(),
    stop_factor=None,
    anchor_start=True,
    minimize_options=None,
    solve_timeout=30,
    verbose=True,
):
    """
    Scan one parameter around its estimated value, re-optimizing all other
    free parameters at each grid point (extras after jitter_frac are optional).
    Returns (grid, profile_cost, profile_params); points not computed because
    of stop_factor have cost NaN.
    """
    param_opt = np.asarray(param_opt, dtype=float)
    grid = _build_grid(param_opt, param_index, calibr_setup["param_bnds"], span, n_points)
    cost_opt = _safe_cost(cost_func, param_opt, calibr_setup, jac_spasity, solve_timeout)
    progress = _Progress(len(grid) - 1)
    cfg = _make_cfg(calibr_setup["param_bnds"], fixed_indices, method, 0.95, 1.0, per_point_workers,
                    n_restarts, jitter_frac, stop_factor, anchor_start, minimize_options, solve_timeout, verbose,
                    progress=progress)
    print(f"Profiling param[{param_index}]: {len(grid) - 1} points, cost_opt = {cost_opt:.8g}", flush=True)
    results = {float(param_opt[param_index]): (cost_opt, param_opt.copy())}

    def on_done(idx, direction, rows):
        """Store completed walk results keyed by parameter value."""
        for r in rows:
            results[r["param_value"]] = (r["cost"], r["x"])

    _run_walks(cost_func, param_opt, cost_opt, {param_index: grid}, [(param_index, -1), (param_index, +1)],
               calibr_setup, jac_spasity, cfg, n_jobs, on_done)
    nan_p = np.full_like(param_opt, np.nan)
    profile_cost = np.array([results.get(float(g), (np.nan, None))[0] for g in grid])
    profile_params = np.array([results[float(g)][1] if float(g) in results else nan_p for g in grid])
    return grid, profile_cost, profile_params


# ----------------------------------------------------------------------
# Confidence intervals, scale
# ----------------------------------------------------------------------

def confidence_interval_from_profile(grid, profile_cost, cost_opt, confidence_level=0.95, dof=1, scale=1.0,
                                     interpolate=False):
    """
    threshold = chi2.ppf(confidence_level, dof) * scale
    CI = smallest/largest grid point with profile_cost - cost_opt <= threshold.
    interpolate=True (extra option): the bounds are instead the linearly interpolated
    threshold crossings between the last point below and the first point above the
    threshold, which does not shrink to single grid points on coarse grids.
    Use identifiability_from_profile to see whether the threshold is crossed on both sides.
    """
    threshold = chi2.ppf(confidence_level, dof) * scale
    grid = np.asarray(grid, dtype=float)
    d = np.asarray(profile_cost, dtype=float) - cost_opt
    below = np.where(d <= threshold)[0]
    if len(below) == 0:
        return None, None
    i_lo, i_hi = below[0], below[-1]
    lo, hi = grid[i_lo], grid[i_hi]
    if interpolate:
        if i_lo > 0 and np.isfinite(d[i_lo - 1]) and d[i_lo - 1] > d[i_lo]:
            lo = grid[i_lo] + (threshold - d[i_lo]) * (grid[i_lo - 1] - grid[i_lo]) / (d[i_lo - 1] - d[i_lo])
        if i_hi < len(grid) - 1 and np.isfinite(d[i_hi + 1]) and d[i_hi + 1] > d[i_hi]:
            hi = grid[i_hi] + (threshold - d[i_hi]) * (grid[i_hi + 1] - grid[i_hi]) / (d[i_hi + 1] - d[i_hi])
    return lo, hi


def identifiability_from_profile(grid, profile_cost, cost_opt, p_hat, confidence_level=0.95, dof=1, scale=1.0,
                                 bounds=None, flat_tol=0.05):
    """
    Classify one profile:
      'identifiable'                    threshold exceeded on both sides of the estimate
      'practically non-identifiable'    on an open side the profile reaches the parameter bound
                                        without exceeding the threshold
      'non-identifiable (flat)'         as above and max Delta < flat_tol * threshold
                                        (hint at structural non-identifiability)
      'undetermined (extend span)'      an open side ends inside the bounds: the grid is too
                                        narrow to decide -> increase span
    bounds : (lower, upper) of the parameter; if None, open sides count as reaching the bound.
    Returns (status, lower_closed, upper_closed).
    """
    threshold = chi2.ppf(confidence_level, dof) * scale
    d = np.asarray(profile_cost, dtype=float) - cost_opt
    grid = np.asarray(grid, dtype=float)
    lower_closed = bool(np.any(d[grid < p_hat] > threshold))
    upper_closed = bool(np.any(d[grid > p_hat] > threshold))
    if lower_closed and upper_closed:
        return "identifiable", True, True
    if bounds is not None:
        lo_b, hi_b = bounds
        tol = 1e-9 * max(1., abs(hi_b - lo_b))
        lower_at_bound = grid.min() <= lo_b + tol
        upper_at_bound = grid.max() >= hi_b - tol
        if (not lower_closed and not lower_at_bound) or (not upper_closed and not upper_at_bound):
            return "undetermined (extend span)", lower_closed, upper_closed
    if np.nanmax(d) < flat_tol * threshold:
        return "non-identifiable (flat)", lower_closed, upper_closed
    return "practically non-identifiable", lower_closed, upper_closed


def count_data_points(cost_func, param, calibr_setup, jac_spasity=None):
    """
    Number of residual terms feeding into cost_func(), counted by temporarily
    swapping in a counting aggregation_func. Every entry
    of J_vect is data in fusion_model's cost functions ([ngs, maldi, platecount]),
    so all are counted (NaN = missing data excluded).
    """
    counting_setup = dict(calibr_setup)
    counts = {}

    def _counting_aggregation(J_vect):
        """Count finite residual entries by data type while providing a finite cost."""
        n_k = [int(np.count_nonzero(np.isfinite(np.asarray(J, dtype=float)))) for J in J_vect]
        counts["n_data"], counts["n_types"] = int(sum(n_k)), int(sum(1 for n in n_k if n > 0))
        return np.nanmean([np.nanmean(J) for J in J_vect])

    counting_setup["aggregation_func"] = _counting_aggregation
    cost_func(np.asarray(param, dtype=float), counting_setup, jac_spasity)
    count_data_points.last_n_types = counts["n_types"]
    return counts["n_data"]


def estimate_profile_scale(cost_func, param_opt, calibr_setup, cost_opt, n_free_params, jac_spasity=None):
    """
    Scale converting cost differences into Delta(-2 log L). Returns (scale, n_data, sigma_hat2).
    * aggregation_func is GaussianNeg2LogLik / GeometricMeanNeg2LogLik: the cost already is
      -2 log L -> scale = 1.
    * cost_sum_and_geometric_mean (G, the calibration cost): linearization of the equal-weight
      -2 log L n_bar * sum_k log SSR_k = N * log G: Delta(-2 log L) ~ N * Delta G / G_opt,
      i.e. scale = G_opt / N (N = total number of data points). sigma_hat2 is returned as None.
      Exact alternative without linearization: GeometricMeanNeg2LogLik.
    * otherwise the estimate for a mean squared residual under i.i.d. Gaussian noise:
      sigma_hat2 = cost_opt, scale = sigma_hat2 / n_data.
    """
    agg = calibr_setup.get("aggregation_func")
    if isinstance(agg, GaussianNeg2LogLik):  # already -2 log L, no counting needed
        return 1.0, int(sum(agg.n_data)), None
    if type(agg).__name__ == "InhibitorObsNeg2LogLik" and isinstance(agg.aggregation_func, GaussianNeg2LogLik):
        return 1.0, int(sum(agg.n_data)), None  # -2 log L of the data plus the measured inhibitor (cost_function)
    if getattr(cost_func, "__name__", "") in ("cost_withS_jax", "cost_direct_jax"):  # counting: numpy cost
        from .cost_function import cost_withS, cost_direct
        cost_func = cost_withS if cost_func.__name__ == "cost_withS_jax" else cost_direct
    n_data = count_data_points(cost_func, param_opt, calibr_setup, jac_spasity)
    if agg is cost_sum_and_geometric_mean:
        if n_data <= 0:
            raise ValueError("n_data <= 0: no data points found in cost_func().")
        return float(cost_opt) / n_data, n_data, None
    if n_data <= 0:
        raise ValueError("n_data <= 0: no data points found in cost_func().")
    sigma_hat2 = cost_opt
    scale = sigma_hat2 / n_data
    return scale, n_data, sigma_hat2


# ----------------------------------------------------------------------
# Full run across all free parameters
# ----------------------------------------------------------------------

def run_profile_likelihood_all(
    cost_func,
    param_opt,
    calibr_setup,
    jac_spasity=None,
    span=0.3,
    n_points=15,
    method="local",
    confidence_level=0.95,
    scale="auto",
    n_jobs=1,
    per_point_workers=1,
    n_restarts=1,
    jitter_frac=0.05,
    out_csv="profile_likelihood_results.csv",
    param_names=None,
    plot=True,
    plot_path="profile_likelihood.png",
    ncols=4,
    # ---- optional extras ----
    profile_indices=None,
    fixed_indices=(),
    refine=False,
    stop_factor=None,
    anchor_start=True,
    minimize_options=None,
    solve_timeout=30,
    resume=True,
    true_params=None,
    verbose=True,
    restart_on_better=False,
    restart_tol=0.5,
    max_restarts=3,
):
    """
    Profile every free parameter:

    cost_func         : cost_func(param, calibr_setup, jac_spasity) -> float, e.g. fm.pest.cost_withS
    param_opt         : full estimated parameter vector (layout of calibr_setup['param_bnds'])
    span, n_points    : grid of n_points values in [p - span*|p|, p + span*|p|] (clipped to the bounds)
    method            : 'local' (L-BFGS-B, warm-started walks) or 'global' (differential_evolution)
    confidence_level  : pointwise threshold chi2.ppf(confidence_level, 1) * scale
    scale             : 'auto' (see estimate_profile_scale) or a float
    n_jobs            : processes. As many or more walks ((parameter, direction) pairs) than n_jobs:
                        one walk per process. Fewer walks, and the refit (refine=True): the
                        finite-difference gradient of each fit is evaluated in n_jobs processes.
    per_point_workers : differential_evolution workers per grid point (method='global' only)
    n_restarts        : starts per grid point incl. the warm start (others: random jitters)
    jitter_frac       : jitter size as a fraction of each parameter's bound width
    out_csv           : CSV with columns param_index, param_value, cost, <one column per parameter>
    param_names       : names for every entry of param_opt (CSV columns and plot titles)
    plot, plot_path, ncols : grid plot of all profiles

    Optional extras:
    profile_indices   : profile only these indices (default: all free)
    fixed_indices     : hold these at param_opt (neither profiled nor re-optimized), e.g. x0
    refine            : first polish param_opt locally with the profiling objective
    stop_factor       : stop a walk once Delta > stop_factor * threshold (None: whole grid)
    anchor_start      : also start each point from param_opt
    minimize_options  : L-BFGS-B options (default maxiter=300, ftol=1e-10, gtol=1e-8), or
                        {'method': 'least_squares', 'maxiter': 200, 'max_outer': 8, 'log_scale': 'auto'}
                        for the trust-region least-squares fit (least_squares_fit.py) at every point;
                        add 'backend': 'jax' for exact derivatives (jax_backend.py): walks then run in
                        n_jobs fresh single-threaded processes
    solve_timeout     : seconds per cost evaluation before it counts as failed
    resume            : skip walks already stored in <out_csv>_partial.csv (same cost_opt)
    true_params       : true parameter vector (in-silico data), marked in the plot
    verbose           : 0/False: only summaries; 1/True: one line per profile point (value, cost,
                        Delta, iterations, time, overall progress with ETA) and the refit's cost every
                        10 iterations; 2: additionally every 10 L-BFGS-B iterations inside each point
    restart_on_better : if a finished walk contains a point with Delta < -restart_tol (the optimum
                        was not a minimum), stop, re-fit from that point (refine) and restart the
                        profiles from the new optimum; at most max_restarts times

    Returns (df, ci_results) with ci_results = {param_index: (lo, hi)}.
    Also writes <out_csv>_summary.json (cost_opt, scale, CIs, identifiability status).
    """
    call_args = dict(locals())  # for a restart from a better optimum
    cost_func = _cost_for_backend(cost_func, minimize_options)
    param_opt = np.asarray(param_opt, dtype=float)
    bnds = calibr_setup["param_bnds"]
    if len(bnds) != len(param_opt):
        raise ValueError(f"len(param_opt)={len(param_opt)} != len(param_bnds)={len(bnds)}")
    names = list(param_names) if param_names is not None else [f"p{j}" for j in range(len(param_opt))]
    lo_all = np.array([b[0] for b in bnds]); hi_all = np.array([b[1] for b in bnds])
    param_opt = np.clip(param_opt, lo_all, hi_all)

    free_idx = free_param_indices(bnds, fixed_indices)
    if profile_indices is None:
        profile_indices = list(free_idx)
    skipped = [i for i in profile_indices if i not in free_idx]
    if skipped:
        print(f"Skipping fixed parameters (nothing to profile): {skipped}")
    profile_indices = [int(i) for i in profile_indices if i in free_idx]

    t_start = time.time()
    if refine:
        param_opt, cost_opt = refine_optimum(cost_func, param_opt, calibr_setup, jac_spasity,
                                             fixed_indices=fixed_indices, minimize_options=minimize_options,
                                             solve_timeout=solve_timeout, n_jobs=n_jobs,
                                             print_every=10 if verbose else 0)
    else:
        cost_opt = _safe_cost(cost_func, param_opt, calibr_setup, jac_spasity, solve_timeout)

    if scale == "auto":
        scale, n_data, sigma_hat2 = estimate_profile_scale(cost_func, param_opt, calibr_setup, cost_opt,
                                                           n_free_params=len(free_idx), jac_spasity=jac_spasity)
        print(f"Auto-estimated scale: n_data={n_data}, sigma_hat^2={sigma_hat2}, scale={scale:.6g}")
    scale = float(scale)
    threshold = chi2.ppf(confidence_level, 1) * scale

    grids = {idx: _build_grid(param_opt, idx, bnds, span, n_points) for idx in profile_indices}
    cfg = _make_cfg(bnds, fixed_indices, method, confidence_level, scale, per_point_workers, n_restarts,
                    jitter_frac, stop_factor, anchor_start, minimize_options, solve_timeout, verbose,
                    param_names=names)

    if method == "global" and n_jobs > 1:
        print("WARNING: method='global' already parallelizes within each grid point via "
              "differential_evolution(workers=...). Keep n_jobs * per_point_workers <= number of cores.")

    # --- resume -------------------------------------------------------
    partial_csv = os.path.splitext(out_csv)[0] + "_partial.csv"
    done_rows, done_tasks = [], set()
    if resume and os.path.exists(partial_csv):
        dfp = pd.read_csv(partial_csv)
        if len(dfp) and np.isclose(dfp["cost_opt"].iloc[0], cost_opt, rtol=1e-9, atol=1e-12):
            done_rows = dfp.to_dict("records")
            done_tasks = set(zip(dfp["param_index"].astype(int), dfp["direction"].astype(int)))
            print(f"Resuming: {len(done_tasks)} walks already in {partial_csv}")
        else:
            old = os.path.splitext(out_csv)[0] + f"_partial_old_{time.strftime('%Y%m%d_%H%M%S')}.csv"
            os.rename(partial_csv, old)
            print(f"{partial_csv} belongs to a different optimum (cost_opt {dfp['cost_opt'].iloc[0]:.10g} vs. "
                  f"{cost_opt:.10g}) -- starting fresh. Old points kept in {old}.")

    tasks = [(i, d) for i in profile_indices for d in (-1, +1) if (i, d) not in done_tasks]
    n_eval = sum(len(grids[i]) - 1 for i in profile_indices)
    n_todo = sum(_n_points_side(grids[i], param_opt[i], d) for i, d in tasks)
    cfg["progress"] = _Progress(n_todo)
    # run information, so that intermediate results (<csv>_partial.csv) can be plotted while running
    with open(os.path.splitext(out_csv)[0] + "_run.json", "w") as f:
        json.dump({"cost_opt": cost_opt, "scale": scale, "confidence_level": confidence_level,
                   "param_opt": param_opt.tolist(), "param_names": names,
                   "profile_indices": profile_indices,
                   "fixed_indices": [int(i) for i in (fixed_indices or ())]}, f, indent=2)
    print(f"Profiling {len(profile_indices)} free parameters, {n_eval} total (parameter, value) evaluations "
          f"({len(tasks)} walks / {n_todo} points to compute, cost_opt={cost_opt:.8g}, "
          f"threshold={threshold:.6g}).", flush=True)
    if stop_factor is not None:
        print(f"  (walks stop once Delta > {stop_factor} x threshold, so fewer points may be needed; "
              f"skipped points count as done in the progress)", flush=True)

    def _records(rows):
        """Convert completed profile-walk results into rows for the output dataframe."""
        recs = []
        for r in rows:
            rec = {"param_index": r["param_index"], "direction": r["direction"], "param_value": r["param_value"],
                   "cost": r["cost"], "success": r["success"], "nit": r.get("nit"), "time_s": r.get("time_s"),
                   "cost_opt": cost_opt}
            for j, pv in enumerate(r["x"]):
                rec[names[j]] = pv
            recs.append(rec)
        return recs

    new_records = []
    state = {"done": 0}

    def on_done(idx, direction, rows):
        """Record a completed walk and persist its results for resumable profiling."""
        recs = _records(rows)
        if recs:
            pd.DataFrame(recs).to_csv(partial_csv, mode="a", index=False, header=not os.path.exists(partial_csv))
        new_records.extend(recs)
        state["done"] += 1
        d_max = max(((r["cost"] - cost_opt) / scale for r in rows), default=float("nan"))
        crossed = d_max > chi2.ppf(confidence_level, 1)
        print(f"[{time.strftime('%H:%M:%S')}] walk {state['done']}/{len(tasks)} finished: param[{idx}] {names[idx]} "
              f"({'+' if direction > 0 else '-'}), {len(rows)} points, max Delta = {d_max:.4g} "
              f"({'threshold crossed' if crossed else 'threshold NOT crossed'}), "
              f"elapsed {_fmt_time(time.time() - t_start)}", flush=True)
        if restart_on_better and rows:
            best = min(rows, key=lambda r: r["cost"])
            d_min = (best["cost"] - cost_opt) / scale
            if d_min < -restart_tol:
                raise _BetterOptimumFound(best["x"], best["cost"], d_min)

    try:
        if restart_on_better and done_rows:  # resumed walks may already contain a better point
            dfr = pd.DataFrame(done_rows)
            i_b = dfr["cost"].idxmin()
            d_b = (dfr.loc[i_b, "cost"] - cost_opt) / scale
            if d_b < -restart_tol:
                raise _BetterOptimumFound(dfr.loc[i_b, names].to_numpy(dtype=float), dfr.loc[i_b, "cost"], d_b)
        _run_walks(cost_func, param_opt, cost_opt, grids, tasks, calibr_setup, jac_spasity, cfg, n_jobs, on_done)
    except _BetterOptimumFound as better:
        print(f"\n[{time.strftime('%H:%M:%S')}] A profile point is lower than the optimum by Delta = {better.delta:.4g}: "
              f"the optimum was not a minimum.", flush=True)
        if max_restarts <= 0:
            print("No restarts left (max_restarts): stopping. Re-fit from the best point in "
                  f"{partial_csv} (full parameter vector in each row) and run again.", flush=True)
            raise
        print(f"Restarting the profile likelihood from the better point (re-fit first, "
              f"{max_restarts - 1} restarts left). Finished walks are discarded.", flush=True)
        if os.path.exists(partial_csv):
            os.rename(partial_csv, os.path.splitext(out_csv)[0] + "_partial_discarded.csv")
        call_args.update(param_opt=better.x, refine=True, max_restarts=max_restarts - 1, resume=False)
        return run_profile_likelihood_all(**call_args)

    # --- assemble (CSV format) -----------------------------
    opt_records = _records([{"param_index": i, "direction": 0, "param_value": float(param_opt[i]),
                             "cost": cost_opt, "success": True, "x": param_opt} for i in profile_indices])
    df_all = pd.DataFrame(done_rows + new_records + opt_records)
    df_all = df_all[df_all["param_index"].isin(profile_indices)]
    df = df_all[["param_index", "param_value", "cost"] + names].sort_values(
        ["param_index", "param_value"]).reset_index(drop=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved profile likelihood results to {out_csv}")

    min_delta = (df["cost"] - cost_opt).min()
    if min_delta < -1e-3 * threshold:
        best = df.loc[df["cost"].idxmin()]
        print(f"WARNING: a profile point has a lower cost than the optimum (Delta={min_delta / scale:.4g} at "
              f"param[{int(best['param_index'])}]={best['param_value']:.6g}); the estimate is not a minimum. "
              f"Consider refine=True or restarting from that point (full vector in the CSV).")

    ci_results = _ci_summary(df, profile_indices, names, param_opt, cost_opt, scale, confidence_level, bnds,
                             os.path.splitext(out_csv)[0] + "_summary.json", true_params=true_params,
                             fixed_indices=fixed_indices)
    print(f"Profile likelihood finished in {_fmt_time(time.time() - t_start)}", flush=True)

    if plot:
        plot_profile_likelihood(df, param_opt, cost_opt, ci_results=ci_results, confidence_level=confidence_level,
                                scale=scale, param_names=names, save_path=plot_path, ncols=ncols,
                                true_params=true_params)
    return df, ci_results


def _ci_summary(df, profile_indices, names, param_opt, cost_opt, scale, confidence_level, bnds, summary_path,
                true_params=None, fixed_indices=(), verbose=True):
    """CIs and identifiability status of every profile, printed and written to summary_path."""
    ci_results, ci_interp, status = {}, {}, {}
    for idx in profile_indices:
        sub = df[df["param_index"] == idx].sort_values("param_value")
        g, pc = sub["param_value"].to_numpy(), sub["cost"].to_numpy()
        ci_results[idx] = confidence_interval_from_profile(g, pc, cost_opt, confidence_level=confidence_level,
                                                           scale=scale)
        status[idx] = identifiability_from_profile(g, pc, cost_opt, param_opt[idx],
                                                   confidence_level=confidence_level, scale=scale,
                                                   bounds=bnds[idx])
        ci_interp[idx] = confidence_interval_from_profile(g, pc, cost_opt, confidence_level=confidence_level,
                                                          scale=scale, interpolate=True)

    if verbose:
        print("\nApprox. confidence intervals (interpolated threshold crossings; "
              "* = threshold not exceeded on that side within the grid):")
        for idx in profile_indices:
            lo_ci, hi_ci = ci_interp[idx]
            st, lc, uc = status[idx]
            tv = "" if true_params is None else f"  true={true_params[idx]:.6g}"
            fmt = lambda v: "None" if v is None else f"{v:.6g}"  # noqa: E731
            print(f"  param[{idx}] {names[idx]} = {param_opt[idx]:.6g}  CI ~= ({fmt(lo_ci)}{'' if lc else '*'}, "
                  f"{fmt(hi_ci)}{'' if uc else '*'})  {st}{tv}")

    with open(summary_path, "w") as f:
        json.dump({"cost_opt": cost_opt, "scale": scale, "confidence_level": confidence_level,
                   "param_opt": np.asarray(param_opt, dtype=float).tolist(), "param_names": names,
                   "fixed_indices": [int(i) for i in (fixed_indices or ())],
                   "ci": {str(i): {"name": names[i], "estimate": float(param_opt[i]),
                                   "lower": None if ci_results[i][0] is None else float(ci_results[i][0]),
                                   "upper": None if ci_results[i][1] is None else float(ci_results[i][1]),
                                   "lower_interp": None if ci_interp[i][0] is None else float(ci_interp[i][0]),
                                   "upper_interp": None if ci_interp[i][1] is None else float(ci_interp[i][1]),
                                   "status": status[i][0], "lower_closed": status[i][1],
                                   "upper_closed": status[i][2]} for i in profile_indices}},
                  f, indent=2)
    print(f"Saved summary (cost_opt, scale, CIs, identifiability) to {summary_path}")
    return ci_results


# ----------------------------------------------------------------------
# Add points to an existing profile run
# ----------------------------------------------------------------------

# direction codes of extension points in <csv>_partial.csv (the main run uses -1/+1, so
# resume=True of run_profile_likelihood_all does not mistake them for finished walks)
_EXT_DIRECTION = {-1: -2, +1: 2, 0: 3}


def _resolve_param_index(key, names):
    """Parameter index from an int index or a name (with or without LaTeX $, \\, {})."""
    import re
    if isinstance(key, (int, np.integer)):
        return int(key)
    norm = lambda n: re.sub(r"[\$\\{}\s]", "", str(n))  # noqa: E731
    hits = [i for i, n in enumerate(names) if n == key or norm(n) == norm(key)]
    if len(hits) != 1:
        raise KeyError(f"parameter {key!r} not found (or not unique) in the CSV columns; use the index. "
                       f"Names: {dict(enumerate(names))}")
    return hits[0]


def _ci_region(existing, costs, p_hat, cost_opt, scale, confidence_level, margin):
    """
    Meaningful region of a profile: the CI (an open side ends at the outermost existing point),
    widened on each side by margin x the distance of that CI bound to p_hat. The threshold
    crossings are interpolated linearly in sqrt(Delta), which is exact for a parabolic profile;
    linear interpolation in Delta puts them far too close to p_hat on coarse, steep profiles.
    """
    order = np.argsort(existing)
    g = np.asarray(existing, dtype=float)[order]
    r = np.sqrt(np.maximum((np.asarray(costs, dtype=float)[order] - cost_opt) / scale, 0.))
    thr = np.sqrt(chi2.ppf(confidence_level, 1))
    below = np.where(r <= thr)[0]
    if len(below) == 0:  # all points above the threshold: only the optimum is meaningful
        return p_hat, p_hat
    i_lo, i_hi = below[0], below[-1]
    lo, hi = g[i_lo], g[i_hi]
    if i_lo > 0 and np.isfinite(r[i_lo - 1]):
        lo = g[i_lo] + (thr - r[i_lo]) * (g[i_lo - 1] - g[i_lo]) / (r[i_lo - 1] - r[i_lo])
    if i_hi < len(g) - 1 and np.isfinite(r[i_hi + 1]):
        hi = g[i_hi] + (thr - r[i_hi]) * (g[i_hi + 1] - g[i_hi]) / (r[i_hi + 1] - r[i_hi])
    return lo - margin * (p_hat - lo), hi + margin * (hi - p_hat)


def _extension_values(spec, existing, lo_b, hi_b, ci_region=None):
    """New values for one parameter from an EXTEND spec (see extend_profile_likelihood)."""
    cur_lo, cur_hi = float(np.min(existing)), float(np.max(existing))
    if isinstance(spec, dict):
        unknown = set(spec) - {"lower", "upper", "n_points", "values", "ci", "margin"}
        if unknown:
            raise ValueError(f"unknown keys {unknown} (allowed: lower, upper, n_points, values, ci, margin)")
        n = int(spec.get("n_points", 5))
        vals = list(np.ravel(spec.get("values", [])))
        if spec.get("upper") is not None:
            vals += list(np.linspace(cur_hi, min(float(spec["upper"]), hi_b), n + 1)[1:])
        if spec.get("lower") is not None:
            vals += list(np.linspace(cur_lo, max(float(spec["lower"]), lo_b), n + 1)[1:])
        if spec.get("ci"):
            r_lo, r_hi = max(ci_region[0], lo_b), min(ci_region[1], hi_b)
            n_ci = max(int(spec["ci"]), 2)
            ci_vals = np.linspace(r_lo, r_hi, n_ci)
            # an evenly spaced grid over the region; skip values next to an existing point
            min_dist = 0.5 * (r_hi - r_lo) / (n_ci - 1)
            ci_vals = [v for v in ci_vals if not np.any(np.abs(np.asarray(existing) - v) < min_dist)]
            vals += ci_vals
    else:
        vals = list(np.ravel(spec))
    vals = np.unique(np.clip(np.asarray(vals, dtype=float), lo_b, hi_b))
    tol = 1e-9 * max(hi_b - lo_b, 1e-12)
    return np.array([v for v in vals if not np.any(np.abs(np.asarray(existing) - v) <= tol)])


def _auto_extend_specs(df, names, param_opt, cost_opt, scale, confidence_level, bnds, indices, n_points):
    """{idx: spec} for every profile side that stays below the threshold and does not end at the bound."""
    threshold = chi2.ppf(confidence_level, 1)
    specs = {}
    for idx in indices:
        sub = df[df["param_index"] == idx]
        lo_b, hi_b = bnds[idx]
        p_hat = float(param_opt[idx])
        tol = 1e-6 * max(hi_b - lo_b, 1e-12)
        spec = {}
        for side, bound, key in ((sub[sub["param_value"] > p_hat + tol], hi_b, "upper"),
                                 (sub[sub["param_value"] < p_hat - tol], lo_b, "lower")):
            vals = side["param_value"].to_numpy()
            edge = (vals.max() if key == "upper" else vals.min()) if len(vals) else p_hat
            d_max = ((side["cost"].to_numpy() - cost_opt) / scale).max() if len(vals) else -np.inf
            if d_max < threshold and abs(edge - bound) > tol:
                spec[key] = bound
        if spec:
            spec["n_points"] = n_points
            specs[idx] = spec
    return specs


def extend_profile_likelihood(
    cost_func,
    calibr_setup,
    out_csv,
    extend,
    jac_spasity=None,
    n_jobs=1,
    n_restarts=3,
    jitter_frac=0.05,
    fixed_indices=None,
    anchor_start=True,
    stop_factor=None,
    minimize_options=None,
    solve_timeout=30,
    verbose=True,
    plot=True,
    plot_path=None,
    ncols=4,
    true_params=None,
    auto_n_points=6,
):
    """
    Add points to the profiles of an existing run of run_profile_likelihood_all, e.g. to
    continue a profile that has not crossed the threshold yet, or to fill gaps.
    Nothing that is already computed is recomputed.

    cost_func, calibr_setup : the same as in the original run (same objective/aggregation_func,
                              data and bounds); checked by re-evaluating the cost at the optimum
    out_csv                 : out_csv of the original run. If it exists (run finished), the new
                              points are merged into it (backup: <csv>_before_extend.csv) and the
                              summary/CIs are updated. Otherwise they are appended to
                              <csv>_partial.csv and become part of the final CSV once the main
                              run (resume=True) finishes.
    extend                  : {parameter: spec}; parameter = index (int) or name as in the CSV
                              columns. spec is one of
                                {'upper': value, 'n_points': n}  n new points from the current
                                                                 largest value up to `value`
                                {'lower': value, 'n_points': n}  ... down to `value`
                                (both keys may be given; n_points per side, default 5)
                                {'values': [...]} or a plain list: arbitrary new values
                                {'ci': n, 'margin': m}           denser profile in the meaningful
                                                                 region: n evenly spaced values over
                                                                 the current (interpolated) CI, widened
                                                                 on each side by m x (distance of that
                                                                 CI bound to the estimate), default
                                                                 m = 0.3; values closer than half the
                                                                 spacing to an existing point are
                                                                 skipped. An open side uses the
                                                                 outermost existing point. 'ci' alone
                                                                 = {'ci': 10}. Can be combined with
                                                                 the other keys.
                              Values are clipped to the bounds; values already present are skipped.
                              extend='auto': every profile side that does not reach the threshold
                              and does not end at the bound gets auto_n_points new points up to the
                              bound (use stop_factor to stop once the threshold is crossed).
                              In a dict, the key 'auto' (value: anything, e.g. True) does the same
                              for all parameters not listed explicitly.
                              extend='ci' (or the key 'ci' in a dict, applied after the other
                              entries): automatic CI densification, see densify_profiles_ci; every
                              profile with fewer than min_points points inside its CI gets denser,
                              in rounds. Value True (defaults) or a dict with any of n_points (10),
                              margin (0.3), min_points (5), max_rounds (3).
    fixed_indices           : as in the original run (None: read from the run files, else ())
    stop_factor             : stop a walk once Delta > stop_factor * threshold (None: all points)
    other arguments         : as in run_profile_likelihood_all

    How (local multistart at every new point, the best fit is kept):
      values beyond the current range: walked outward, starts from the outermost existing point
        (then the previous new point), the optimum (anchor_start) and n_restarts - 1 random jitters
      values inside the range: starts from BOTH neighbouring existing points, the optimum and
        n_restarts - 1 random jitters (a single bad neighbour cannot pass on a worse local minimum)
    Returns the updated profile DataFrame.
    """
    if extend == "ci" or (isinstance(extend, dict) and "ci" in extend):  # automatic CI densification
        args = dict(locals())
        rest = {} if extend == "ci" else {k: v for k, v in extend.items() if k != "ci"}
        ci_opts = {} if extend == "ci" or extend["ci"] is True else dict(extend["ci"])
        unknown = set(ci_opts) - {"n_points", "margin", "min_points", "max_rounds"}
        if unknown:
            raise ValueError(f"unknown 'ci' options {unknown} (allowed: n_points, margin, min_points, max_rounds)")
        args.pop("extend")
        if rest:
            extend_profile_likelihood(extend=rest, **{**args, "plot": False})
        args.pop("auto_n_points")
        return densify_profiles_ci(**args, **ci_opts)

    cost_func = _cost_for_backend(cost_func, minimize_options)
    base = os.path.splitext(out_csv)[0]
    partial_csv = base + "_partial.csv"
    final_exists = os.path.exists(out_csv)
    df, names, scale, cost_opt, param_opt = _read_csv_and_summary(out_csv, "auto")
    info = {}
    for p in (base + "_summary.json", base + "_run.json"):
        if os.path.exists(p):
            with open(p) as f:
                info = json.load(f)
            break
    if "param_opt" not in info:
        raise FileNotFoundError(f"No {base}_summary.json or {base}_run.json with the optimum found; "
                                f"they are written by run_profile_likelihood_all.")
    confidence_level = float(info.get("confidence_level", 0.95))
    if fixed_indices is None:
        fixed_indices = info.get("fixed_indices", ())
    bnds = calibr_setup["param_bnds"]
    if len(bnds) != len(names):
        raise ValueError(f"calibr_setup has {len(bnds)} parameters, the CSV {len(names)}: different model setup.")

    # the objective must be the one of the original run
    c_check = _safe_cost(cost_func, param_opt, calibr_setup, jac_spasity, solve_timeout)
    if not np.isclose(c_check, cost_opt, rtol=1e-6, atol=1e-9):
        raise ValueError(f"Cost at the stored optimum = {c_check:.10g}, but the run has cost_opt = {cost_opt:.10g}. "
                         f"cost_func/calibr_setup differ from the original run (objective, data, bounds?).")

    free_idx = free_param_indices(bnds, fixed_indices)
    cfg = _make_cfg(bnds, fixed_indices, "local", confidence_level, scale, 1, n_restarts, jitter_frac,
                    stop_factor, anchor_start, minimize_options, solve_timeout, verbose, param_names=names)

    if isinstance(extend, str):
        if extend != "auto":
            raise ValueError("extend must be a dict or 'auto'")
        extend = {"auto": True}
    extend = dict(extend)
    if extend.pop("auto", None):
        explicit = {_resolve_param_index(k, names) for k in extend}
        indices = [int(i) for i in sorted(df["param_index"].unique()) if i in free_idx and i not in explicit]
        auto = _auto_extend_specs(df, names, param_opt, cost_opt, scale, confidence_level, bnds, indices,
                                  auto_n_points)
        print(f"auto: {len(auto)} profiles do not reach the threshold on at least one side: "
              + ", ".join(f"param[{i}] {names[i]} ({'/'.join(k for k in ('lower', 'upper') if k in sp)})"
                          for i, sp in auto.items()))
        extend.update(auto)

    tasks = []
    for key, spec in extend.items():
        idx = _resolve_param_index(key, names)
        if idx not in free_idx:
            print(f"Skipping param[{idx}] {names[idx]}: fixed in this run (fixed_indices or bounds).")
            continue
        sub = df[df["param_index"] == idx]
        # existing points incl. the optimum, each with its full parameter vector
        pts = [(float(param_opt[idx]), np.asarray(param_opt, dtype=float))]
        pts += [(float(r["param_value"]), r[names].to_numpy(dtype=float)) for _, r in sub.iterrows()]
        existing = np.array([v for v, _ in pts])
        lo_b, hi_b = bnds[idx]
        if isinstance(spec, str):
            if spec != "ci":
                raise ValueError(f"param[{idx}]: spec {spec!r} must be a dict, a list of values or 'ci'")
            spec = {"ci": 10}
        ci_region = None
        if isinstance(spec, dict) and spec.get("ci"):
            costs = np.concatenate([[cost_opt], sub["cost"].to_numpy(dtype=float)])
            ci_region = _ci_region(existing, costs, float(param_opt[idx]), cost_opt, scale, confidence_level,
                                   float(spec.get("margin", 0.3)))
            print(f"param[{idx}] {names[idx]}: CI region incl. margin [{ci_region[0]:.6g}, {ci_region[1]:.6g}]")
        new = _extension_values(spec, existing, lo_b, hi_b, ci_region)
        if len(new) == 0:
            print(f"param[{idx}] {names[idx]}: no new values (already computed or outside the bounds "
                  f"[{lo_b:g}, {hi_b:g}]).")
            continue
        cur_lo, cur_hi = existing.min(), existing.max()
        x_at = lambda v: pts[int(np.argmin(np.abs(existing - v)))][1]  # noqa: E731
        above, below = new[new > cur_hi], new[new < cur_lo][::-1]
        inside = new[(new > cur_lo) & (new < cur_hi)]
        if len(above):
            tasks.append((idx, _EXT_DIRECTION[+1], above, x_at(cur_hi)))
        if len(below):
            tasks.append((idx, _EXT_DIRECTION[-1], below, x_at(cur_lo)))
        for v in inside:  # multistart from both neighbours (+ optimum, + n_restarts - 1 jitters)
            left = pts[int(np.argmax(np.where(existing < v, existing, -np.inf)))][1]
            right = pts[int(np.argmin(np.where(existing > v, existing, np.inf)))][1]
            tasks.append((idx, _EXT_DIRECTION[0], np.array([v]), left, [right]))
        print(f"param[{idx}] {names[idx]}: current range [{cur_lo:.6g}, {cur_hi:.6g}], "
              f"{len(new)} new points: {np.round(new, 6).tolist()}")
    if not tasks:
        print("Nothing to compute.")
        return df

    n_todo = sum(len(t[2]) for t in tasks)
    cfg["progress"] = _Progress(n_todo)
    threshold = chi2.ppf(confidence_level, 1) * scale
    print(f"Extending {len(set(t[0] for t in tasks))} profiles: {len(tasks)} walks / {n_todo} points "
          f"(cost_opt={cost_opt:.8g}, threshold={threshold:.6g}).", flush=True)
    if final_exists and not os.path.exists(base + "_before_extend.csv"):
        import shutil
        shutil.copy(out_csv, base + "_before_extend.csv")
        print(f"Backup of the original results: {base}_before_extend.csv")

    t_start = time.time()
    state = {"done": 0}

    def on_done(idx, direction, rows):
        """Save the points of a finished walk right away (safe against interruptions)."""
        if not rows:
            return
        recs = []
        for r in rows:
            rec = {"param_index": r["param_index"], "direction": direction, "param_value": r["param_value"],
                   "cost": r["cost"], "success": r["success"], "nit": r.get("nit"), "time_s": r.get("time_s"),
                   "cost_opt": cost_opt}
            rec.update({names[j]: pv for j, pv in enumerate(r["x"])})
            recs.append(rec)
        new_df = pd.DataFrame(recs)
        # always also in <csv>_partial.csv: a later run_profile_likelihood_all(resume=True) rebuilds
        # the final CSV from it, so the new points are kept
        new_df.to_csv(partial_csv, mode="a", index=False, header=not os.path.exists(partial_csv))
        if final_exists:
            old = pd.read_csv(out_csv)
            merged = pd.concat([old, new_df[["param_index", "param_value", "cost"] + names]], ignore_index=True)
            merged.sort_values(["param_index", "param_value"]).reset_index(drop=True).to_csv(out_csv, index=False)
        state["done"] += 1
        d = [(r["cost"] - cost_opt) / scale for r in rows]
        print(f"[{time.strftime('%H:%M:%S')}] walk {state['done']}/{len(tasks)} finished: param[{idx}] {names[idx]}, "
              f"{len(rows)} points, Delta {min(d):.4g} ... {max(d):.4g}, elapsed {_fmt_time(time.time() - t_start)}",
              flush=True)
        if min(d) < -1e-3 * chi2.ppf(confidence_level, 1):
            print(f"  WARNING: a new point is below the optimum (Delta = {min(d):.4g}); the optimum is not a minimum.",
                  flush=True)

    _run_walks(cost_func, param_opt, cost_opt, {}, tasks, calibr_setup, jac_spasity, cfg, n_jobs, on_done)
    print(f"Extension finished in {_fmt_time(time.time() - t_start)}", flush=True)

    if final_exists:
        df = pd.read_csv(out_csv)
        print(f"Merged the new points into {out_csv}")
        profile_indices = sorted(int(i) for i in df["param_index"].unique())
        _ci_summary(df, profile_indices, names, param_opt, cost_opt, scale, confidence_level, bnds,
                    base + "_summary.json", true_params=true_params, fixed_indices=fixed_indices)
    else:
        print(f"The main run has not finished: new points appended to {partial_csv}; they are included in "
              f"{out_csv} when the run finishes (resume=True).")
    if plot:
        df_plot = plot_profile_likelihood_from_csv(out_csv, confidence_level=confidence_level, scale=scale,
                                                   save_path=plot_path or base + "_plot.png", ncols=ncols,
                                                   true_params=true_params)
        plt.close(df_plot)
    df, *_ = _read_csv_and_summary(out_csv, scale)
    return df


def _ci_point_counts(out_csv, indices, confidence_level):
    """({idx: points inside the CI incl. the estimate}, names) of a run."""
    df, names, scale, cost_opt, p_opt = _read_csv_and_summary(out_csv, "auto")
    n_in = {}
    for idx in indices:
        sub = df[df["param_index"] == idx]
        g = np.concatenate([[p_opt[idx]], sub["param_value"].to_numpy(dtype=float)])
        c = np.concatenate([[cost_opt], sub["cost"].to_numpy(dtype=float)])
        g, keep = np.unique(g, return_index=True)  # the estimate is usually also a row of the CSV
        lo, hi = _ci_region(g, c[keep], p_opt[idx], cost_opt, scale, confidence_level, margin=0.)
        n_in[idx] = int(np.sum((g >= lo) & (g <= hi)))
    return n_in, names


def densify_profiles_ci(
    cost_func,
    calibr_setup,
    out_csv,
    n_points=10,
    margin=0.3,
    min_points=5,
    max_rounds=3,
    profile_indices=None,
    all_first=False,
    plot=True,
    plot_path=None,
    ncols=4,
    true_params=None,
    **extend_kwargs,
):
    """
    Denser profiles inside and slightly outside the CIs of an existing run, with the profiles
    chosen automatically: every profile with fewer than min_points points inside its
    (interpolated) CI, incl. the estimate, gets n_points evenly spaced values over the CI widened
    by margin x (distance of each CI bound to the estimate) (spec 'ci' of extend_profile_likelihood).
    Repeated for the profiles still below min_points, with twice as many values per round so that
    the new values fall between the existing ones, at most max_rounds rounds.

    profile_indices : profiles to check (default: all in the CSV)
    all_first       : True: round 1 densifies all profiles (smoother curves), not only the sparse ones
    extend_kwargs   : other arguments of extend_profile_likelihood (n_jobs, n_restarts, fixed_indices,
                      minimize_options, ...); stop_factor is not used (all values are computed)
    Returns the updated profile DataFrame.
    """
    base = os.path.splitext(out_csv)[0]
    confidence_level = 0.95
    for p in (base + "_summary.json", base + "_run.json"):
        if os.path.exists(p):
            with open(p) as f:
                confidence_level = float(json.load(f).get("confidence_level", 0.95))
            break
    extend_kwargs.pop("stop_factor", None)
    if profile_indices is None:
        profile_indices = sorted(int(i) for i in _read_csv_and_summary(out_csv, "auto")[0]["param_index"].unique())
    n_in, names = _ci_point_counts(out_csv, profile_indices, confidence_level)
    todo = [i for i in profile_indices if all_first or n_in[i] < min_points]
    for rnd in range(1, max(max_rounds, 1) + 1):
        if not todo:
            break
        n_ci = n_points * 2 ** (rnd - 1)
        print(f"\n--- CI round {rnd}/{max_rounds}: {n_ci} values over the CI region of {len(todo)} profiles: "
              + ", ".join(f"{names[i]} ({n_in[i]} in CI)" for i in todo), flush=True)
        extend_profile_likelihood(cost_func, calibr_setup, out_csv,
                                  {i: {"ci": n_ci, "margin": margin} for i in todo},
                                  stop_factor=None, plot=False, ncols=ncols, true_params=true_params,
                                  **extend_kwargs)
        n_in, names = _ci_point_counts(out_csv, profile_indices, confidence_level)
        todo = [i for i in profile_indices if n_in[i] < min_points]
    if todo:
        print(f"WARNING: fewer than min_points={min_points} points inside the CI after {max_rounds} rounds: "
              + ", ".join(f"param[{i}] {names[i]} ({n_in[i]})" for i in todo), flush=True)
    else:
        print(f"All checked profiles have at least {min_points} points inside the CI.", flush=True)
    if plot:
        plt.close(plot_profile_likelihood_from_csv(out_csv, confidence_level=confidence_level,
                                                   save_path=plot_path or base + "_plot.png", ncols=ncols,
                                                   true_params=true_params))
    return _read_csv_and_summary(out_csv, "auto")[0]


def run_profile_likelihood_adaptive(
    cost_func,
    param_opt,
    calibr_setup,
    jac_spasity=None,
    out_csv="profile_likelihood_results.csv",
    extend_to_ci=True,
    max_extend_rounds=5,
    extend_factor=1.0,
    extend_n_points=6,
    extend_stop_factor=2.0,
    ci_n_points=10,
    ci_margin=0.3,
    min_ci_points=5,
    max_ci_rounds=3,
    extend_n_restarts=3,
    plot=True,
    plot_path="profile_likelihood.png",
    ncols=4,
    **run_kwargs,
):
    """
    Profile likelihood in three stages, each stored in out_csv as it finishes (an
    interrupted call can be repeated: stage 1 resumes, stages 2/3 skip computed values):

      1. run_profile_likelihood_all on the usual grid (span, n_points, ... in run_kwargs)
      2. extend_to_ci=True: at most max_extend_rounds rounds; in each, every profile side that
         does not cross the threshold and does not end at the bound gets extend_n_points new
         points from its current end e up to e + extend_factor x (e - estimate), clipped to the
         bound (extend_factor=1: the distance to the estimate doubles per round; None: straight
         to the bound). A walk stops once Delta > extend_stop_factor x threshold (None: all
         points). Sides still open after the last round are listed and stay open.
      3. ci_n_points > 0: ci_n_points evenly spaced points over the (interpolated) CI of every
         profile, widened on each side by ci_margin x (distance of that CI bound to the
         estimate), i.e. a denser profile inside and slightly outside the CI (spec 'ci' of
         extend_profile_likelihood). Values next to an existing point are skipped.
         Repeated (at most max_ci_rounds rounds in total) for the profiles that still have fewer
         than min_ci_points points inside the CI (incl. the estimate), with twice as many values
         per round (ci_n_points x 2^(round-1)), so that the new values fall between the existing
         ones.

    run_kwargs        : all other arguments of run_profile_likelihood_all (span, n_points,
                         method, confidence_level, scale, n_jobs, n_restarts, fixed_indices,
                         profile_indices, minimize_options, solve_timeout, true_params, ...);
                         the shared ones are also used in stages 2 and 3
    extend_n_restarts  : n_restarts of the new points in stages 2 and 3
    plot, plot_path, ncols : grid plot of the profiles after each step (<plot_path>_1step.png,
                         _2step, _3step; skipped steps have no plot) and of the final profiles
                         (plot_path)
    Returns (df, ci_results) as run_profile_likelihood_all, for the final profiles.
    """
    shared = {k: run_kwargs[k] for k in ("n_jobs", "jitter_frac", "fixed_indices", "anchor_start",
                                         "minimize_options", "solve_timeout", "verbose", "true_params")
              if k in run_kwargs}
    do_extend = extend_to_ci and max_extend_rounds > 0
    n_stages = 1 + bool(do_extend) + bool(ci_n_points)
    confidence_level = run_kwargs.get("confidence_level", 0.95)
    bnds = calibr_setup["param_bnds"]
    ext_args = dict(jac_spasity=jac_spasity, n_restarts=extend_n_restarts, ncols=ncols, **shared)
    plot_base, plot_ext = os.path.splitext(plot_path)
    step_path = lambda k: f"{plot_base}_{k}step{plot_ext}"  # noqa: E731

    def plot_step(k):
        """Grid plot of the profiles after step k (<plot_path>_<k>step.png)."""
        if plot:
            plt.close(plot_profile_likelihood_from_csv(out_csv, confidence_level=confidence_level,
                                                       save_path=step_path(k), ncols=ncols,
                                                       true_params=shared.get("true_params")))

    print(f"[{time.strftime('%H:%M:%S')}] Stage 1/{n_stages}: profile likelihood on the initial grid", flush=True)
    df, ci_results = run_profile_likelihood_all(cost_func, param_opt, calibr_setup, jac_spasity=jac_spasity,
                                                out_csv=out_csv, plot=plot, plot_path=step_path(1),
                                                ncols=ncols, **run_kwargs)
    profile_indices = sorted(int(i) for i in df["param_index"].unique())

    if do_extend:
        print(f"\n[{time.strftime('%H:%M:%S')}] Stage 2/{n_stages}: extend profiles until the threshold is "
              f"crossed (at most {max_extend_rounds} rounds)", flush=True)
        for rnd in range(1, max_extend_rounds + 1):
            df, names, scale, cost_opt, p_opt = _read_csv_and_summary(out_csv, "auto")
            specs = _auto_extend_specs(df, names, p_opt, cost_opt, scale, confidence_level, bnds,
                                       profile_indices, extend_n_points)
            if not specs:
                print(f"All profiles cross the threshold or end at the bound (after {rnd - 1} rounds).")
                break
            if extend_factor is not None:  # limited step instead of straight to the bound
                for idx, spec in specs.items():
                    vals = df.loc[df["param_index"] == idx, "param_value"].to_numpy()
                    for key, edge, bound in (("upper", vals.max(), bnds[idx][1]), ("lower", vals.min(), bnds[idx][0])):
                        if key in spec and edge != p_opt[idx]:
                            target = edge + extend_factor * (edge - p_opt[idx])
                            spec[key] = min(target, bound) if key == "upper" else max(target, bound)
            print(f"\n--- extension round {rnd}/{max_extend_rounds} ---", flush=True)
            extend_profile_likelihood(cost_func, calibr_setup, out_csv, specs, stop_factor=extend_stop_factor,
                                      plot=False, **ext_args)
        else:
            df, names, scale, cost_opt, p_opt = _read_csv_and_summary(out_csv, "auto")
            still_open = _auto_extend_specs(df, names, p_opt, cost_opt, scale, confidence_level, bnds,
                                            profile_indices, extend_n_points)
            if still_open:
                print(f"WARNING: max_extend_rounds={max_extend_rounds} reached; threshold still not crossed for: "
                      + ", ".join(f"param[{i}] {names[i]} ({'/'.join(k for k in ('lower', 'upper') if k in sp)})"
                                  for i, sp in still_open.items()), flush=True)
        plot_step(2)

    if ci_n_points:
        print(f"\n[{time.strftime('%H:%M:%S')}] Stage {n_stages}/{n_stages}: denser profiles inside and around "
              f"the CIs", flush=True)
        densify_profiles_ci(cost_func, calibr_setup, out_csv, n_points=ci_n_points, margin=ci_margin,
                            min_points=min_ci_points, max_rounds=max_ci_rounds, profile_indices=profile_indices,
                            all_first=True, plot=False, **ext_args)  # round 1: all profiles (smoother curves)
        plot_step(3)
    if plot:  # final profiles also under plot_path itself
        plt.close(plot_profile_likelihood_from_csv(out_csv, confidence_level=confidence_level, save_path=plot_path,
                                                   ncols=ncols, true_params=shared.get("true_params")))

    if n_stages > 1:
        df, names, scale, cost_opt, _ = _read_csv_and_summary(out_csv, "auto")
        ci_results = {idx: confidence_interval_from_profile(sub["param_value"].to_numpy(), sub["cost"].to_numpy(),
                                                            cost_opt, confidence_level, scale=scale)
                      for idx, sub in df.sort_values("param_value").groupby("param_index")}
    return df, ci_results


# ----------------------------------------------------------------------
# Polish existing profiles: refit every point from its neighbours
# ----------------------------------------------------------------------
_PG = {}


def _polish_init(cost_func, calibr_setup, jac_spasity, free_idx, minimize_options, solve_timeout, tol):
    die_with_parent()
    _PG.update(cost_func=cost_func, calibr_setup=calibr_setup, jac_spasity=jac_spasity, free_idx=free_idx,
               minimize_options=minimize_options, solve_timeout=solve_timeout, tol=tol, evaluator=None)


def _polish_task(task):
    return _polish_profile(*task, **_PG)


def _polish_profile(idx, values, costs, xs, name, cost_opt, scale, *, cost_func, calibr_setup, jac_spasity,
                    free_idx, minimize_options, solve_timeout, tol, evaluator=None):
    """Upward then downward sweep over the sorted points of one profile: each point is refitted from the
    (current) solution of its neighbour; the lower cost is kept. Returns (idx, costs, xs, n_improved)."""
    costs = np.array(costs, dtype=float)
    xs = [np.array(x, dtype=float) for x in xs]
    opt_idx = [j for j in free_idx if j != idx]
    n_improved = 0
    order_up = list(range(1, len(values)))
    order_down = list(range(len(values) - 2, -1, -1))
    for sweep, order, nb in (("up", order_up, -1), ("down", order_down, +1)):
        for k in order:
            x_start = xs[k + nb].copy()
            x_start[idx] = values[k]
            c, x, ok, nit = _fit_others(cost_func, x_start, opt_idx, calibr_setup, jac_spasity, method="local",
                                        minimize_options=minimize_options, solve_timeout=solve_timeout,
                                        evaluator=evaluator, label=f"{name} {values[k]:.6g}")
            if c < costs[k] - tol:
                print(f"  [{time.strftime('%H:%M:%S')}] param[{idx}] {name} = {values[k]:.6g} ({sweep}): "
                      f"Delta {(costs[k] - cost_opt) / scale:.4g} -> {(c - cost_opt) / scale:.4g}", flush=True)
                costs[k], xs[k] = c, x
                n_improved += 1
    return idx, costs, xs, n_improved


def polish_profile_likelihood(cost_func, calibr_setup, out_csv, profile_indices=None, jac_spasity=None, n_jobs=1,
                              fixed_indices=None, minimize_options=None, solve_timeout=30, tol=1e-6,
                              true_params=None, plot=True, plot_path=None, ncols=4):
    """
    Refit the points of existing profiles from their neighbours, to remove jumps where points ended in a
    worse local minimum (a profile is the LOWEST cost at each fixed value, so it changes smoothly).
    For every profile: an upward sweep (each point started from the solution of its left neighbour), then a
    downward sweep (from the right neighbour); a point is replaced only if the new fit is lower by more
    than tol. No new values are added (see extend_profile_likelihood for that).

    cost_func, calibr_setup : as in the original run (checked at the optimum, as in extend_profile_likelihood)
    out_csv                 : out_csv of the original run (final CSV; otherwise <csv>_partial.csv)
    profile_indices         : profiles to polish (default: all in the CSV)
    n_jobs                  : processes; profiles in parallel if there are at least n_jobs of them, else one
                              after another with a parallel gradient / Jacobian in n_jobs processes
    minimize_options        : as in run_profile_likelihood_all (e.g. {'method': 'least_squares', 'maxiter': 200})
    Backup: <csv>_before_polish.csv (once). Updates the CSV(s), summary JSON (CIs) and plot.
    Returns the updated DataFrame.
    """
    import shutil
    cost_func = _cost_for_backend(cost_func, minimize_options)
    base = os.path.splitext(out_csv)[0]
    partial_csv = base + "_partial.csv"
    final_exists = os.path.exists(out_csv)
    df, names, scale, cost_opt, param_opt = _read_csv_and_summary(out_csv, "auto")
    info = {}
    for p in (base + "_summary.json", base + "_run.json"):
        if os.path.exists(p):
            with open(p) as f:
                info = json.load(f)
            break
    confidence_level = float(info.get("confidence_level", 0.95))
    if fixed_indices is None:
        fixed_indices = info.get("fixed_indices", ())
    bnds = calibr_setup["param_bnds"]
    if len(bnds) != len(names):
        raise ValueError(f"calibr_setup has {len(bnds)} parameters, the CSV {len(names)}: different model setup.")
    c_check = _safe_cost(cost_func, param_opt, calibr_setup, jac_spasity, solve_timeout)
    if not np.isclose(c_check, cost_opt, rtol=1e-6, atol=1e-9):
        raise ValueError(f"Cost at the stored optimum = {c_check:.10g}, but the run has cost_opt = {cost_opt:.10g}. "
                         f"cost_func/calibr_setup differ from the original run (objective, noise model, data, bounds?).")
    free_idx = free_param_indices(bnds, fixed_indices)
    indices = sorted(int(i) for i in df["param_index"].unique())
    if profile_indices is not None:
        indices = [i for i in indices if i in set(int(j) for j in profile_indices)]

    tasks = []
    for idx in indices:
        sub = df[df["param_index"] == idx].sort_values("param_value")
        sub = sub.drop_duplicates("param_value", keep="first")
        if len(sub) < 2:
            continue
        tasks.append((idx, sub["param_value"].to_numpy(dtype=float), sub["cost"].to_numpy(dtype=float),
                      [r[names].to_numpy(dtype=float) for _, r in sub.iterrows()], names[idx], cost_opt, scale))
    n_fits = sum(2 * (len(t[1]) - 1) for t in tasks)
    print(f"Polishing {len(tasks)} profiles: {n_fits} refits (each point once from each neighbour)", flush=True)
    if final_exists and not os.path.exists(base + "_before_polish.csv"):
        shutil.copy(out_csv, base + "_before_polish.csv")
        print(f"Backup of the original results: {base}_before_polish.csv")

    t0 = time.time()
    n_total = [0]

    def save(idx, values, costs, xs, n_improved):
        n_total[0] += n_improved
        if n_improved:
            for path_ in ([out_csv] if final_exists else []) + ([partial_csv] if os.path.exists(partial_csv) else []):
                d = pd.read_csv(path_)
                for v, c, x in zip(values, costs, xs):
                    rows = (d["param_index"] == idx) & np.isclose(d["param_value"], v, rtol=0, atol=1e-12)
                    if rows.any():
                        d.loc[rows, "cost"] = c
                        d.loc[rows, names] = np.tile(x, (int(rows.sum()), 1))
                d.to_csv(path_, index=False)
        print(f"[{time.strftime('%H:%M:%S')}] param[{idx}] {names[idx]}: {n_improved} points improved, "
              f"elapsed {_fmt_time(time.time() - t0)}", flush=True)

    n_jobs = n_jobs if n_jobs and n_jobs > 0 else (os.cpu_count() or 1)
    kw = dict(cost_func=cost_func, calibr_setup=calibr_setup, jac_spasity=jac_spasity, free_idx=free_idx,
              minimize_options=minimize_options, solve_timeout=solve_timeout, tol=tol)
    jax_backend = _is_jax(minimize_options)
    if jax_backend and n_jobs > 1 and len(tasks) > 1:
        n_proc = min(n_jobs, len(tasks))
        print(f"Polishing {len(tasks)} profiles in {n_proc} parallel processes (JAX backend)", flush=True)
        with _spawn_pool(n_proc, _polish_init, (cost_func, calibr_setup, jac_spasity, free_idx, minimize_options,
                                                solve_timeout, tol)) as pool:
            for idx, costs, xs, n_imp in pool.imap_unordered(_polish_task, tasks):
                t = next(t for t in tasks if t[0] == idx)
                save(idx, t[1], costs, xs, n_imp)
    elif jax_backend:
        for t in tasks:
            idx, costs, xs, n_imp = _polish_profile(*t, **kw, evaluator=None)
            save(idx, t[1], costs, xs, n_imp)
    elif n_jobs > 1 and len(tasks) >= n_jobs:
        print(f"Polishing {len(tasks)} profiles in {n_jobs} parallel processes", flush=True)
        with mp.Pool(processes=n_jobs, initializer=_polish_init,
                     initargs=(cost_func, calibr_setup, jac_spasity, free_idx, minimize_options, solve_timeout,
                               tol)) as pool:
            for idx, costs, xs, n_imp in pool.imap_unordered(_polish_task, tasks):
                t = next(t for t in tasks if t[0] == idx)
                save(idx, t[1], costs, xs, n_imp)
    else:
        with CostEvaluator(_TimedCost(cost_func, solve_timeout), calibr_setup, jac_spasity,
                           n_jobs=n_jobs if n_jobs > 1 else 1) as ev:
            for t in tasks:
                idx, costs, xs, n_imp = _polish_profile(*t, **kw, evaluator=ev if n_jobs > 1 else None)
                save(idx, t[1], costs, xs, n_imp)
    print(f"Polishing finished in {_fmt_time(time.time() - t0)}: {n_total[0]} points improved", flush=True)

    df, names, scale, cost_opt, param_opt = _read_csv_and_summary(out_csv, "auto")
    d_min = (df["cost"].min() - cost_opt) / scale
    if d_min < -1e-3 * chi2.ppf(confidence_level, 1):
        best = df.loc[df["cost"].idxmin()]
        print(f"WARNING: a polished point is below the optimum (Delta = {d_min:.4g} at param[{int(best['param_index'])}]"
              f" = {best['param_value']:.6g}): the optimum is not the minimum. Re-fit from that point (full vector in "
              f"the CSV row) and use update_profile_optimum.")
    if final_exists:
        _ci_summary(df, sorted(int(i) for i in df["param_index"].unique()), names, param_opt, cost_opt, scale,
                    confidence_level, bnds, base + "_summary.json", true_params=true_params,
                    fixed_indices=fixed_indices)
    if plot:
        fig = plot_profile_likelihood_from_csv(out_csv, confidence_level=confidence_level, scale=scale,
                                               save_path=plot_path or base + "_plot.png", ncols=ncols,
                                               true_params=true_params)
        plt.close(fig)
    return df


def copy_result_to_profile_json(result_json, profile_csv, cost=None):
    """
    Just copy the parameter values of a calibration result into the JSON files of a profile run,
    without any model evaluation: param_ode of result_json (e.g. Result_calibration*.json)
    becomes param_opt (and the 'estimate' of every CI entry) in <csv>_summary.json and
    <csv>_run.json. The profile points, cost_opt and the CIs are not changed, so Delta in the
    plots stays relative to the old cost_opt; pass cost=<value of the profiling objective at the
    new parameters> to replace cost_opt as well (the 'cost' in the result JSON is the calibration
    objective and is not used). For a consistent update use update_profile_optimum instead.
    Backup of each changed file: <name>_before_copy.json (once).
    """
    import shutil
    with open(result_json) as f:
        param = np.asarray(json.load(f)["param_ode"], dtype=float)
    base = os.path.splitext(profile_csv)[0]
    changed = []
    for p in (base + "_summary.json", base + "_run.json"):
        if not os.path.exists(p):
            continue
        with open(p) as f:
            d = json.load(f)
        if len(d.get("param_opt", param)) != len(param):
            raise ValueError(f"{result_json} has {len(param)} parameters, {p} {len(d['param_opt'])}")
        bak = os.path.splitext(p)[0] + "_before_copy.json"
        if not os.path.exists(bak):
            shutil.copy(p, bak)
        d["param_opt"] = param.tolist()
        for i, entry in (d.get("ci") or {}).items():
            entry["estimate"] = float(param[int(i)])
        if cost is not None:
            d["cost_opt"] = float(cost)
        with open(p, "w") as f:
            json.dump(d, f, indent=2)
        changed.append(p)
    if not changed:
        raise FileNotFoundError(f"No {base}_summary.json or {base}_run.json found")
    print(f"Copied param_ode of {result_json} to " + ", ".join(changed)
          + ("" if cost is None else f" (cost_opt = {cost})"))
    return param


def update_profile_optimum(cost_func, calibr_setup, out_csv, param_new, jac_spasity=None, solve_timeout=30,
                           true_params=None, plot=True, plot_path=None, ncols=4, force=False, backend="numpy"):
    """
    Use a new optimum (e.g. a better local minimization saved in Result_calibration*.json) as the
    reference of an existing profile run, without recomputing the profiles:
      * cost_opt = profiling objective at param_new (cost_func with calibr_setup of the original run,
        i.e. the same objective; it is evaluated here, the calibration cost in the JSON is not used),
      * the optimum row of every profile is replaced by param_new,
      * <csv>_summary.json / _run.json (cost_opt, param_opt, CIs, identifiability) are rewritten,
        and cost_opt in <csv>_partial.csv is updated, so that resume / extend_profile_likelihood
        continue with the new optimum.
    Backups: <csv>_before_update.csv, <csv>_summary_before_update.json (once).
    The profile points stay valid only if the model setup is unchanged: same objective and the
    same free parameters. A parameter that is profiled in the run but fixed in the new result
    (fixed_params) makes the profiles incomparable -> error (force=True to override).
    Returns the updated DataFrame.
    """
    import shutil
    cost_func = _cost_for_backend(cost_func, {"backend": backend})  # backend: as used for the profiles
    base = os.path.splitext(out_csv)[0]
    partial_csv = base + "_partial.csv"
    df, names, scale, cost_old, param_old = _read_csv_and_summary(out_csv, "auto")
    info = {}
    for p in (base + "_summary.json", base + "_run.json"):
        if os.path.exists(p):
            with open(p) as f:
                info = json.load(f)
            break
    confidence_level = float(info.get("confidence_level", 0.95))
    fixed_indices = info.get("fixed_indices", [])
    bnds = calibr_setup["param_bnds"]
    param_new = np.asarray(param_new, dtype=float)
    if len(param_new) != len(names):
        raise ValueError(f"param_new has {len(param_new)} entries, the profile run {len(names)}")

    # same free parameters as in the run?
    profiled = sorted(int(i) for i in df["param_index"].unique())
    now_fixed = [i for i in profiled if bnds[i][1] <= bnds[i][0]]
    if now_fixed and not force:
        raise ValueError(f"Parameters {[names[i] for i in now_fixed]} are profiled in this run but fixed in the "
                         f"new setup/result: the profile points were computed with them free and are not "
                         f"comparable. Compute new profiles (or force=True).")
    changed_fixed = [i for i in range(len(names)) if (bnds[i][1] <= bnds[i][0] or i in fixed_indices)
                     and not np.isclose(param_new[i], param_old[i])]
    if changed_fixed and not force:
        raise ValueError(f"Fixed parameters differ between the run and the new optimum: "
                         f"{[(names[i], param_old[i], param_new[i]) for i in changed_fixed]}. "
                         f"The profiles were computed with the old values (force=True to override).")

    cost_new = _safe_cost(cost_func, param_new, calibr_setup, jac_spasity, solve_timeout)
    print(f"Old optimum: cost_opt = {cost_old:.10g}; new optimum: cost = {cost_new:.10g} "
          f"(Delta = {(cost_new - cost_old) / scale:.4g})")
    if cost_new > cost_old + 1e-9 * max(1., abs(cost_old)) and not force:
        raise ValueError("The new parameters have a higher profiling cost than the old optimum: keeping the old "
                         "reference (check the objective / OBJECTIVE setting; force=True to override).")

    if os.path.exists(out_csv):
        if not os.path.exists(base + "_before_update.csv"):
            shutil.copy(out_csv, base + "_before_update.csv")
        dff = pd.read_csv(out_csv)
        tol = 1e-12 * max(1., abs(cost_old))
        is_opt = np.zeros(len(dff), dtype=bool)
        for i in profiled:
            is_opt |= ((dff["param_index"] == i) & np.isclose(dff["param_value"], param_old[i], rtol=0, atol=1e-12)
                       & (np.abs(dff["cost"] - cost_old) <= tol)).to_numpy()
        dff = dff[~is_opt]
        opt_rows = pd.DataFrame([{"param_index": i, "param_value": float(param_new[i]), "cost": cost_new,
                                  **{n: v for n, v in zip(names, param_new)}} for i in profiled])
        dff = pd.concat([dff, opt_rows], ignore_index=True).sort_values(["param_index", "param_value"])
        dff.reset_index(drop=True).to_csv(out_csv, index=False)
        print(f"Updated the optimum rows in {out_csv} (backup: {base}_before_update.csv)")
    if os.path.exists(partial_csv):
        dfp = pd.read_csv(partial_csv)
        dfp["cost_opt"] = cost_new
        dfp.to_csv(partial_csv, index=False)
        print(f"Updated cost_opt in {partial_csv}")
    for p in (base + "_summary.json", base + "_run.json"):
        if os.path.exists(p):
            if p.endswith("_summary.json") and not os.path.exists(base + "_summary_before_update.json"):
                shutil.copy(p, base + "_summary_before_update.json")
            with open(p) as f:
                d = json.load(f)
            d.update(cost_opt=cost_new, param_opt=param_new.tolist())
            with open(p, "w") as f:
                json.dump(d, f, indent=2)

    df, names, scale, cost_opt, param_opt = _read_csv_and_summary(out_csv, "auto")
    d_min = (df["cost"].min() - cost_opt) / scale
    if d_min < -1e-3 * chi2.ppf(confidence_level, 1):
        best = df.loc[df["cost"].idxmin()]
        print(f"WARNING: a profile point is still below the new optimum (Delta = {d_min:.4g} at "
              f"param[{int(best['param_index'])}] = {best['param_value']:.6g}): the new optimum is not the minimum "
              f"either; its full parameter vector is in the CSV row.")
    if os.path.exists(out_csv):
        _ci_summary(df, profiled, names, param_opt, cost_opt, scale, confidence_level, bnds,
                    base + "_summary.json", true_params=true_params, fixed_indices=fixed_indices)
    if plot:
        fig = plot_profile_likelihood_from_csv(out_csv, confidence_level=confidence_level, scale=scale,
                                               save_path=plot_path or base + "_plot.png", ncols=ncols,
                                               true_params=true_params)
        plt.close(fig)
    return df


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------

def _pct():
    """Return a percent marker compatible with the active Matplotlib text renderer."""
    return r"\%" if plt.rcParams["text.usetex"] else "%"


def _draw_profile(ax, x, y, p_hat, threshold_y, ci, true_val=None, confidence_level=0.95):
    """Draw a profile curve, estimate, threshold, confidence interval, and optional truth."""
    ax.plot(x, y, "o-", color="#4E89B1", lw=1.5, ms=4)
    ax.axvline(p_hat, color="#D06062", ls="--", lw=1.2, label="estimate")
    if true_val is not None:
        ax.axvline(true_val, color="#386641", ls="-.", lw=1.2, label="true value")
    y_lo, y_hi = np.nanmin(y), np.nanmax(y)
    pad = 0.1 * max(y_hi - y_lo, 1e-8)
    ax.set_ylim(y_lo - pad, max(y_hi, threshold_y) + pad)
    ax.axhline(threshold_y, color="gray", ls=":", lw=1.2, label=f"{int(confidence_level*100)}{_pct()} threshold")
    if ci is not None and ci[0] is not None and ci[1] is not None:
        ax.axvspan(ci[0], ci[1], color="#4E89B1", alpha=0.12)


def plot_profile_likelihood(
    df,
    param_opt,
    cost_opt,
    ci_results=None,
    confidence_level=0.95,
    scale=1.0,
    param_names=None,
    save_path=None,
    ncols=4,
    true_params=None,
):
    """
    Grid of subplots, one per profiled parameter (optional true_params).
    The y-axis is Delta(-2 log L) = (cost - cost_opt) / scale.
    """
    free_idx = sorted(df["param_index"].unique())
    n = len(free_idx)
    ncols = min(ncols, n) if n > 0 else 1
    nrows = int(np.ceil(n / ncols))
    threshold = chi2.ppf(confidence_level, 1)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows), squeeze=False)
    axes_flat = axes.flatten()
    for ax, idx in zip(axes_flat, free_idx):
        sub = df[df["param_index"] == idx].sort_values("param_value")
        x = sub["param_value"].to_numpy()
        y = (sub["cost"].to_numpy() - cost_opt) / scale
        ci = ci_results.get(idx) if ci_results is not None else \
            confidence_interval_from_profile(x, sub["cost"].to_numpy(), cost_opt, confidence_level, scale=scale)
        _draw_profile(ax, x, y, param_opt[idx], threshold, ci,
                      None if true_params is None else true_params[idx], confidence_level)
        name = None
        if param_names is not None:
            name = param_names.get(idx) if isinstance(param_names, dict) else (
                param_names[idx] if idx < len(param_names) else None)
        ax.set_title(name if name else f"param[{idx}]", fontsize=12)
        ax.set_xlabel("parameter value", fontsize=10)
        ax.set_ylabel(r"$\Delta(-2\log L)$", fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in axes_flat[n:]:
        ax.axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved plot to {save_path}")
    return fig


_META_COLS = ("param_index", "direction", "param_value", "cost", "success", "nit", "time_s", "cost_opt")


def _read_csv_and_summary(csv_path, scale, param_opt=None):
    """
    Profile points + (scale, cost_opt, param_opt) for plotting.
    * <csv> (finished run): CSV + <csv>_summary.json.
    * otherwise <csv>_partial.csv (run still going or stopped): all finished walks
      + <csv>_run.json (written when the walks start). Missing information falls back
      to: cost_opt from the partial CSV, scale = 1 (-2 log L objective), param_opt as
      passed (e.g. from Result_calibration*.json) or the lowest-cost point.
    """
    base = os.path.splitext(csv_path)[0]
    partial_csv = base + "_partial.csv"
    info = None
    for p in (base + "_summary.json", base + "_run.json"):
        if os.path.exists(p):
            with open(p) as f:
                info = json.load(f)
            break

    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        names = [c for c in df.columns if c not in _META_COLS]
    elif os.path.exists(partial_csv):
        dfp = pd.read_csv(partial_csv)
        names = [c for c in dfp.columns if c not in _META_COLS]
        n_walks = len(dfp.groupby(["param_index", "direction"]))
        print(f"NOTE: {csv_path} does not exist yet (run not finished?). Plotting the intermediate results "
              f"from {partial_csv}: {n_walks} finished walks, {len(dfp)} points.")
        if info is None:
            info = {"cost_opt": float(dfp["cost_opt"].iloc[0])}
        if param_opt is None and "param_opt" in info:
            param_opt = np.asarray(info["param_opt"], dtype=float)
        # add the optimum to every profile (as in the final CSV) if it is known
        rows = [dfp[["param_index", "param_value", "cost"] + names]]
        if param_opt is not None:
            opt = {n: v for n, v in zip(names, param_opt)}
            rows.append(pd.DataFrame([{"param_index": i, "param_value": param_opt[i], "cost": info["cost_opt"],
                                       **opt} for i in sorted(dfp["param_index"].unique())]))
        df = pd.concat(rows, ignore_index=True).sort_values(["param_index", "param_value"]).reset_index(drop=True)
    else:
        folder = os.path.dirname(csv_path) or "."
        found = sorted(f for f in os.listdir(folder) if f.endswith(".csv")) if os.path.isdir(folder) else []
        raise FileNotFoundError(f"Neither {csv_path} nor {partial_csv} exists. CSV files in {folder}: "
                                f"{found if found else 'none (folder missing or empty)'}")

    cost_opt = float(info["cost_opt"]) if info else float(df["cost"].min())
    if scale == "auto" or scale is None:
        if info and "scale" in info:
            scale = info["scale"]
        else:
            scale = 1.0
            print("NOTE: no scale information found, using scale = 1 (correct for the -2 log L objective). "
                  "Pass scale=<value> otherwise.")
    if info and "param_opt" in info:
        param_opt = np.asarray(info["param_opt"], dtype=float)
    elif param_opt is None:  # estimate = grid point with the lowest cost of each profile
        param_opt = np.full(len(names), np.nan)
        for idx, sub in df.groupby("param_index"):
            param_opt[idx] = sub.loc[sub["cost"].idxmin(), "param_value"]
    return df, names, float(scale), cost_opt, np.asarray(param_opt, dtype=float)


def rereference_to_best(df, names, cost_opt, param_opt, scale=1.0, confidence_level=0.95, verbose=True):
    """
    If profile points have a lower cost than the optimum the run started from (the refit
    did not reach the minimum), use the best point found as the reference instead:
    cost_ref = lowest cost of all profile points, param_ref = its full parameter vector.
    The rows of the old optimum (one per profile, cost == cost_opt) are dropped, since
    that point is not a minimum of the profile. Profile points themselves are unchanged:
    each is the best fit with that parameter fixed, independent of the reference.
    Returns (df, cost_ref, param_ref, shift); shift = (cost_ref - cost_opt) / scale <= 0.
    """
    i_best = df["cost"].idxmin()
    c_best = float(df.loc[i_best, "cost"])
    tol = 1e-3 * chi2.ppf(confidence_level, 1) * scale
    if c_best >= cost_opt - tol:
        return df, cost_opt, np.asarray(param_opt, dtype=float), 0.0
    best = df.loc[i_best]
    param_ref = best[names].to_numpy(dtype=float) if all(n in df.columns for n in names) else np.asarray(param_opt)
    df_new = df[~np.isclose(df["cost"], cost_opt, rtol=0, atol=1e-9 * max(1., abs(cost_opt)))].reset_index(drop=True)
    shift = (c_best - cost_opt) / scale
    if verbose:
        print(f"NOTE: the best profile point is lower than the optimum by Delta = {shift:.4g} "
              f"(param[{int(best['param_index'])}] = {best['param_value']:.6g}). Using it as the reference "
              f"(reference='best'); the old optimum points are dropped.")
    return df_new, c_best, param_ref, shift


def plot_profile_likelihood_from_csv(
    csv_path,
    confidence_level=0.95,
    scale="auto",
    save_path=None,
    ncols=4,
    true_params=None,
    param_opt=None,
    reference="optimum",
):
    """
    Regenerate the grid plot from a CSV written by run_profile_likelihood_all. scale='auto'
    reads the scale from <csv>_summary.json. If the run has not finished, the finished
    walks in <csv>_partial.csv are plotted. param_opt: estimate, used only if the run
    files don't contain it.
    reference: 'optimum' (Delta relative to the optimum of the run) or 'best' (relative
               to the lowest cost found, if a profile point beat the optimum; see
               rereference_to_best).
    """
    df, names, scale, cost_opt, param_opt = _read_csv_and_summary(csv_path, scale, param_opt)
    if reference == "best":
        df, cost_opt, param_opt, _ = rereference_to_best(df, names, cost_opt, param_opt, scale, confidence_level)
    ci = {idx: confidence_interval_from_profile(sub["param_value"].to_numpy(), sub["cost"].to_numpy(), cost_opt,
                                                confidence_level, scale=scale)
          for idx, sub in df.sort_values("param_value").groupby("param_index")}
    return plot_profile_likelihood(df, param_opt, cost_opt, ci_results=ci, confidence_level=confidence_level,
                                   scale=scale, param_names=names, save_path=save_path, ncols=ncols,
                                   true_params=true_params)


def plot_profile_likelihood_individual(
    csv_path,
    confidence_level=0.95,
    scale="auto",
    out_dir=".",
    file_prefix="profile_",
    file_ext="png",
    figsize=(5.5, 4.0),
    true_params=None,
    param_opt=None,
    reference="optimum",
):
    """
    One figure per parameter. Returns {param_index: file path}.
    """
    import re
    os.makedirs(out_dir, exist_ok=True)
    df, names, scale, cost_opt, param_opt = _read_csv_and_summary(csv_path, scale, param_opt)
    if reference == "best":
        df, cost_opt, param_opt, _ = rereference_to_best(df, names, cost_opt, param_opt, scale, confidence_level)
    threshold = chi2.ppf(confidence_level, 1)

    def _sanitize(name):
        """Convert a parameter label into a safe filename component."""
        s = re.sub(r"[\$\\{}\^]", "", name)
        return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")

    saved = {}
    for idx, sub in df.sort_values("param_value").groupby("param_index"):
        x = sub["param_value"].to_numpy()
        y = (sub["cost"].to_numpy() - cost_opt) / scale
        ci = confidence_interval_from_profile(x, sub["cost"].to_numpy(), cost_opt, confidence_level, scale=scale)
        fig, ax = plt.subplots(figsize=figsize)
        _draw_profile(ax, x, y, param_opt[idx], threshold, ci,
                      None if true_params is None else true_params[idx], confidence_level)
        ax.set_xlabel(names[idx], fontsize=16)
        ax.set_ylabel(r"$\Delta(-2\log L)$")
        fig.tight_layout()
        fpath = os.path.join(out_dir, f"{file_prefix}{idx:02d}_{_sanitize(names[idx])}.{file_ext}")
        fig.savefig(fpath, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved[idx] = fpath
        print(f"Saved {fpath}")
    return saved
