#!/usr/bin/env python3

import os
import glob
import json
import time
import multiprocessing as mp
import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.optimize._differentialevolution import DifferentialEvolutionSolver

from .. import model as mdl
from fusion_model.tools.dataframe_functions import extract_observables_from_df


optimization_history = []
output_file = 'out/optimization_history1.csv'
output_file2 = 'out/optimization_history2.csv'
output_file_predict = 'out/optimization_history_predict.csv'
output_file_local = 'out/optimization_history_local.csv'


def calculate_model_params(cost_func, calibr_setup, local_polish=False, local_options=None, maxiter=1000):
    """
    Global optimization (differential_evolution) of the model parameters.

    local_polish  : if True, the best point found by the global search is refined by a
                    local L-BFGS-B minimization (see local_optimization). The global search
                    stops after few generations and without scipy's own polishing, so its
                    result is usually close to, but not at, a local minimum.
    local_options : dict of keyword arguments for local_optimization
                    (e.g. {'maxiter': 1000, 'n_restarts': 3}).
    maxiter       : max. number of differential evolution generations.
    Returns (param_opt, cost_opt); with local_polish the refined values.
    """
    jac_spasity = mdl.jacobian_sparsity(np.shape(calibr_setup['dfs'][1])[0])
    with open(output_file, "w") as f:
        output = "iteration,"
        for i in range(len(calibr_setup['param_bnds'])):
            output += f"p{i},"
        f.write(output+"cost\n")
    data_array = extract_observables_from_df(calibr_setup['dfs'])
    calibr_setup['data_array'] = data_array
    optim_output = optimization_func(cost_func, calibr_setup['param_bnds'], args=(calibr_setup, jac_spasity),
                                     workers=calibr_setup['workers'], maxiter=maxiter)
    param_opt, cost_opt = np.array(optim_output.x), optim_output.fun
    if local_polish:
        param_opt, cost_opt = local_optimization(cost_func, param_opt, calibr_setup, jac_spasity=jac_spasity,
                                                 **(local_options or {}))
    return param_opt, cost_opt


# Local refinement of a (global) optimization result
# ----------------------------------------------------------------------
# Parallel cost evaluation / finite-difference gradient for L-BFGS-B
# ----------------------------------------------------------------------
_EVAL = {}


def die_with_parent():
    """
    Worker initializer: the worker gets SIGTERM as soon as its parent process dies
    (Linux prctl PR_SET_PDEATHSIG). Without this, killing the main process (kill <PID>,
    or a crash) leaves the pool workers running as orphans. No-op on other systems.
    """
    try:
        import ctypes
        import signal as _signal
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, _signal.SIGTERM)  # 1 = PR_SET_PDEATHSIG
        if os.getppid() == 1:  # parent already gone before prctl took effect
            os._exit(1)
    except Exception:
        pass


_CORE_LOCK = None   # open lock file of the core this worker holds (released when the process ends)


def _pin_to_free_core():
    """Pin this process to one CPU core that no other worker holds and return it (None if all are taken).
    Cores are claimed with lock files /tmp/mdfm_cores_<uid>/core_<c>.lock (flock, released automatically when the
    process ends), so workers of different runs on the same machine get different cores."""
    global _CORE_LOCK
    import fcntl
    d = f'/tmp/mdfm_cores_{os.getuid()}'
    try:
        os.makedirs(d, exist_ok=True)
        for c in sorted(os.sched_getaffinity(0)):
            f = open(os.path.join(d, f'core_{c}.lock'), 'w')
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                continue
            os.sched_setaffinity(0, {c})
            _CORE_LOCK = f
            return c
    except OSError:
        pass
    return None


def jax_worker_init():
    """Initializer of 'spawn' worker processes for the JAX backend: die with the parent, one core per process (the
    processes themselves run in parallel), no GPU memory preallocation.
    One core: the XLA CPU client of jax 0.12 ignores --xla_cpu_multi_thread_eigen and starts a thread pool of the size
    of the visible cores (about 1.9 cores per worker, 170 threads), which oversubscribes the machine when every core
    runs a worker. A worker pinned to one core is faster per Jacobian (0.28 vs 0.33 s, 4 species) and uses one core.
    The worker is pinned to a free core (_pin_to_free_core) before JAX starts; if every core is taken, it is pinned to
    one core only while the JAX client starts (one-thread pool) and may then run anywhere. MDFM_PIN_CORES=0: off."""
    die_with_parent()
    os.environ.setdefault('XLA_FLAGS', '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    if os.environ.get('MDFM_PIN_CORES', '1') == '0' or not hasattr(os, 'sched_setaffinity'):
        return
    if _pin_to_free_core() is None:
        cores = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {min(cores)})
        try:
            import jax
            jax.devices()   # CPU client with a one-thread pool
        finally:
            os.sched_setaffinity(0, cores)


def _eval_init(cost_func, calibr_setup, jac_spasity):
    """Initialize a worker's shared objective and calibration arguments."""
    die_with_parent()
    _EVAL.update(cost_func=cost_func, calibr_setup=calibr_setup, jac_spasity=jac_spasity)


def _eval_one(x):
    """Evaluate one parameter vector using the worker's configured objective."""
    try:
        c = float(_EVAL['cost_func'](x, _EVAL['calibr_setup'], _EVAL['jac_spasity']))
    except Exception:
        return 1e10
    return c if np.isfinite(c) else 1e10


class CostEvaluator:
    """
    Evaluates cost_func(x, calibr_setup, jac_spasity) for a list of full parameter
    vectors, in a pool of n_jobs processes (n_jobs > 1) or serially. Use as a
    context manager so the pool is closed afterwards.
    """
    def __init__(self, cost_func, calibr_setup, jac_spasity=None, n_jobs=1):
        """Create a serial or process-pool evaluator for the supplied objective."""
        self.n_jobs = int(n_jobs) if n_jobs and n_jobs > 0 else (os.cpu_count() or 1)
        self.pool = None
        self.args = (cost_func, calibr_setup, jac_spasity)
        if self.n_jobs > 1:
            self.pool = mp.Pool(processes=self.n_jobs, initializer=_eval_init, initargs=self.args)
        else:
            _eval_init(*self.args)

    def __call__(self, xs):
        """Evaluate the objective for each full parameter vector in xs."""
        if self.pool is not None:
            return np.array(self.pool.map(_eval_one, xs, chunksize=1))
        return np.array([_eval_one(x) for x in xs])

    def close(self):
        """Shut down the worker pool and restore the serial evaluator state."""
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None
        _eval_init(*self.args)  # later calls still work (serially) instead of returning the penalty

    def __enter__(self):
        """Return this evaluator for use in a context manager."""
        return self

    def __exit__(self, exc_type, *exc):
        """Close the evaluator, terminating workers if the managed block failed."""
        if exc_type is not None and self.pool is not None:  # error / Ctrl+C: don't wait for running tasks
            self.pool.terminate()
            self.pool = None
        self.close()


def fd_fun_and_grad(evaluator, x_template, free, lo, hi, rel_step=None):
    """
    Returns fg(z) -> (cost, gradient) for minimize(..., jac=True), where z are the
    entries `free` of the full vector x_template. The gradient is a forward finite
    difference with scipy's default step (sqrt(eps) * max(1, |z|)); a step that would
    leave the bounds is taken backwards. All n_free + 1 cost evaluations of one call
    are done in one batch by `evaluator` (in parallel if it has a pool).
    """
    x_template = np.asarray(x_template, dtype=float)
    free = np.asarray(free, dtype=int)
    lo, hi = np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    rel_step = np.sqrt(np.finfo(float).eps) if rel_step is None else rel_step

    def fg(z):
        """Evaluate cost and a finite-difference gradient for the free parameters."""
        z = np.asarray(z, dtype=float)
        x0 = x_template.copy()
        x0[free] = z
        h = rel_step * np.maximum(1., np.abs(z))
        h = np.where(z + h > hi, -h, h)
        h = (z + h) - z  # exactly representable step
        xs = [x0]
        for i, j in enumerate(free):
            x = x0.copy()
            x[j] = z[i] + h[i]
            xs.append(x)
        c = evaluator(xs)
        return float(c[0]), (c[1:] - c[0]) / h

    return fg


class _LocalObjective:
    """Cost as a function of the free parameters only (picklable for multiprocessing)."""
    def __init__(self, cost_func, param_init, free, calibr_setup, jac_spasity):
        """Store the full parameter template and the indices optimized locally."""
        self.cost_func, self.param_init, self.free = cost_func, param_init, free
        self.calibr_setup, self.jac_spasity = calibr_setup, jac_spasity

    def full(self, z):
        """Insert free-parameter values into a copy of the full parameter vector."""
        x = self.param_init.copy()
        x[self.free] = z
        return x

    def __call__(self, z):
        """Evaluate the objective for free-parameter values, returning a penalty on failure."""
        try:
            c = self.cost_func(self.full(z), self.calibr_setup, self.jac_spasity)
        except Exception:
            return 1e10
        return c if np.isfinite(c) else 1e10


last_concentration = None   # A of the last local_optimization with estimated A (conc_starts)


def _history_header(n_param):
    """Header line of an optimization history CSV (columns as in optimization_history1.csv)."""
    return 'iteration,' + ''.join(f'p{i},' for i in range(n_param)) + 'cost\n'


class _LiveHistory(list):
    """History list [(full parameter vector, cost), ...] that also appends every entry to a CSV file
    as soon as it is recorded, so the progress of a start survives an interrupted run."""
    def __init__(self, fname, n_param):
        """Start the CSV file fname (None: plain list) with its header."""
        super().__init__()
        self.fname = fname
        if fname:
            with open(fname, 'w') as fh:
                fh.write(_history_header(n_param))

    def append(self, item):
        """Store (x, cost) and write it as the next CSV row."""
        super().append(item)
        if self.fname:
            x, c = item
            with open(self.fname, 'a') as fh:
                fh.write(f'{len(self)},' + ''.join(f'{p},' for p in x) + f'{c}\n')


def best_from_history(history_file):
    """
    Best (lowest-cost) point in the per-start histories <history_file>_start<r>.csv of a local
    optimization, e.g. to recover the progress of an interrupted run (the files are written live).
    Returns (param, cost, start) or None if no history exists.
    """
    base, ext = os.path.splitext(history_file)
    best = None
    for f in glob.glob(f'{base}_start*{ext}'):
        # invalid_raise=False: skip a last line cut off when the run was killed while writing it
        data = np.atleast_2d(np.genfromtxt(f, delimiter=',', skip_header=1, invalid_raise=False))
        data = data[np.all(np.isfinite(data), axis=1)] if data.size else data
        if data.size == 0:
            continue
        i = int(np.argmin(data[:, -1]))
        if best is None or data[i, -1] < best[1]:
            best = (data[i, 1:-1], float(data[i, -1]), int(f[len(base) + 6:-len(ext)]))
    return best


class _StopCheck:
    """Stop criterion of one start (picklable): returns a reason once max_minutes have passed since the
    start began or once stop_file exists, otherwise None."""
    def __init__(self, max_minutes=None, stop_file=None):
        """Start the clock now (in the worker process)."""
        self.deadline = None if max_minutes is None else time.time() + 60. * max_minutes
        self.stop_file = stop_file

    def __call__(self):
        """Reason to stop (str) or None."""
        if self.deadline is not None and time.time() > self.deadline:
            return 'time limit reached'
        if self.stop_file and os.path.exists(self.stop_file):
            return f'stop file {self.stop_file} found'
        if getattr(self, 'start_stop_file', None) and os.path.exists(self.start_stop_file):
            try:
                reason = open(self.start_stop_file).read().strip()
            except OSError:
                reason = ''
            return reason or 'much slower than the finished starts (slow_factor)'
        return None


def _local_run(task):
    """One L-BFGS-B run (one start of the multistart).
    grad_jobs > 1: the finite-difference gradient is evaluated in a pool of grad_jobs
    processes (only possible in the main process, i.e. when the starts run sequentially).
    live_file: CSV to which every history entry is appended immediately (None: off)."""
    r, objective, z0, bounds, options, print_every, grad_jobs, live_file = task
    history = _LiveHistory(live_file, len(objective.param_init))
    backend = options.get('backend', 'numpy')
    stop_check = _StopCheck(options.get('max_minutes'), options.get('stop_file'))
    t_start = time.time()
    stopped = ['']   # reason if the start was stopped early (timing file)

    def _timing(n_iter, n_eval, cost, ok):
        """One line per finished start in options['timing_file'] (appended; small writes, atomic)."""
        tf = options.get('timing_file')
        if not tf:
            return
        t_end = time.time()
        from ..tools.run_info import process_info
        pi = process_info()   # worker: pid, cores it may run on (pinned: one), threads
        aff = ';'.join(str(c) for c in (pi['cpu_affinity'] or []))
        line = (f'{r},{t_start:.1f},{t_end:.1f},{(t_end - t_start) / 60.:.3f},{n_iter},{n_eval},{cost:.10g},'
                f'{bool(ok)},"{stopped[0]}",{pi["pid"]},"{aff}",{pi["n_threads"]}\n')
        try:
            with open(tf, 'a') as fh:
                fh.write(line)
        except OSError:
            pass
    run_dir = options.get('slow_dir')   # slow_factor: start time of this start for the watcher, its own stop file
    if run_dir:
        with open(os.path.join(run_dir, f'{r}.t0'), 'w') as fh:
            fh.write(str(time.time()))
        stop_check.start_stop_file = os.path.join(run_dir, f'{r}.stop')
    if options.get('method') == 'least_squares':
        from .least_squares_fit import least_squares_fit
        x_start = objective.full(z0)
        conc = (options.get('conc_starts') or [None] * (r + 1))[r]
        conc_out = {}
        c, x, ok, njev = least_squares_fit(
            objective.cost_func, x_start, objective.free, objective.calibr_setup,
            residual_func=options.get('residual_func'), jac_spasity=objective.jac_spasity, n_jobs=grad_jobs,
            log_scale=options.get('log_scale', 'auto'), maxiter=options['maxiter'],
            max_outer=options.get('max_outer', 8), label=f'[start {r}]', print_every=print_every,
            history=history, backend=backend, stop_check=stop_check, conc_start=conc, conc_out=conc_out,
            **(options.get('ls_tol') or {}))
        conc_txt = ''.join(f', A {k} = {v:.6g}' for k, v in conc_out.items() if k != 'offset')
        print(f'  [start {r}] cost = {c:.10g}, Jacobians = {njev}, success = {ok} (least_squares){conc_txt}', flush=True)
        stopped[0] = stop_check() or ''   # stopped early (time limit, stop file, slow / hopeless): reason in the timing file
        _timing(njev, '', float(c), ok)
        return r, np.array(x)[objective.free], float(c), bool(ok), list(history), conc_out or None

    def callback(intermediate_result):
        """Record the current full parameter vector and cost during a local run."""
        history.append((objective.full(intermediate_result.x), float(intermediate_result.fun)))
        reason = stop_check()
        if reason:
            stopped[0] = reason
            print(f'  [start {r}] stopped ({reason}), cost = {intermediate_result.fun:.10g}', flush=True)
            raise StopIteration  # minimize returns the current point
        if print_every and len(history) % print_every == 0:
            print(f'  [start {r}] iteration {len(history)}: cost = {intermediate_result.fun:.10g}', flush=True)

    lbfgs_options = {k: v for k, v in options.items() if k not in ('backend', 'max_minutes', 'stop_file', 'timing_file')}
    if backend == 'jax':  # exact gradient by automatic differentiation
        from .jax_backend import jax_cost_for
        jc = jax_cost_for(objective.calibr_setup)

        def fg(z):
            c, g = jc.value_and_grad(objective.full(z))
            return c, g[objective.free]
        res = minimize(fg, z0, jac=True, method='L-BFGS-B', bounds=bounds, callback=callback, options=lbfgs_options)
    elif grad_jobs > 1:
        lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
        with CostEvaluator(objective.cost_func, objective.calibr_setup, objective.jac_spasity,
                           n_jobs=grad_jobs) as ev:
            fg = fd_fun_and_grad(ev, objective.param_init, objective.free, lo, hi)
            res = minimize(fg, z0, jac=True, method='L-BFGS-B', bounds=bounds, callback=callback,
                           options=lbfgs_options)
    else:
        res = minimize(objective, z0, method='L-BFGS-B', bounds=bounds, callback=callback, options=lbfgs_options)
    print(f'  [start {r}] cost = {res.fun:.10g}, iterations = {res.nit}, success = {res.success} ({res.message})',
          flush=True)
    _timing(res.nit, res.nfev, float(res.fun), res.success)
    return r, np.array(res.x), float(res.fun), bool(res.success), list(history)


def apply_fixed_values(calibr_setup, fixed_values, param=None, names=None, verbose=True):
    """
    Hold parameters at given values (e.g. non-identifiable ones set to 0): returns a copy of
    calibr_setup whose param_bnds are (value, value) for these indices, so that every optimizer
    and the profile likelihood treat them as fixed; the value may lie outside the normal bounds.
    fixed_values : {index: value}
    param        : full parameter vector; if given, a copy with the fixed values is returned too
    Returns calibr_setup (and the parameter vector if param is given).
    """
    fixed_values = {int(i): float(v) for i, v in (fixed_values or {}).items()}
    bnds = list(calibr_setup['param_bnds'])
    for i, v in fixed_values.items():
        if not 0 <= i < len(bnds):
            raise IndexError(f'fixed parameter index {i} outside 0..{len(bnds) - 1}')
        if verbose:
            old = bnds[i]
            name = names[i] if names is not None else f'param[{i}]'
            print(f'Fixed: [{i}] {name} = {v:g} (bounds were {old})', flush=True)
        bnds[i] = (v, v)
    setup = dict(calibr_setup, param_bnds=tuple(bnds))
    if param is None:
        return setup
    x = np.array(param, dtype=float)
    for i, v in fixed_values.items():
        x[i] = v
    return setup, x


def fixed_values_record(fixed_values, names=None):
    """{'index': {'name': ..., 'value': ...}} for the result JSON (see apply_fixed_values)."""
    return {str(int(i)): {'name': None if names is None else names[int(i)], 'value': float(v)}
            for i, v in (fixed_values or {}).items()}


def local_optimization(cost_func, param_init, calibr_setup, jac_spasity=None, maxiter=500, ftol=1e-12, gtol=1e-8,
                       n_restarts=1, jitter_frac=0.02, seed=0, history_file=output_file_local, print_every=10,
                       n_jobs=1, maxfun=None, method='L-BFGS-B', residual_func=None, log_scale='auto',
                       start_points=None, max_outer=8, fixed_values=None, backend='numpy',
                       checkpoint_func=None, max_minutes=None, stop_file='auto', n_agree=None, agree_rtol=1e-6,
                       ls_tol=None, slow_factor=None, hopeless=None, conc_starts=None):
    """
    L-BFGS-B minimization of cost_func starting from param_init (e.g. the result of
    differential_evolution) to reach the exact local optimum.

    method      : 'L-BFGS-B' (default) or 'least_squares': trust-region least squares on the
                  residuals with reweighting for the aggregation, parameters scaled to [0, 1]
                  (log10 for wide positive ranges, log_scale='auto'), see least_squares_fit.py.
                  Much faster convergence for ill-conditioned problems. maxiter is then the max.
                  number of residual evaluations per least-squares solve, max_outer the max.
                  number of reweighting steps. residual_func: signed residuals belonging to
                  cost_func (default: known for fm.pest.cost_withS).
    ls_tol      : method='least_squares' only: tolerances passed to least_squares_fit, any of ftol, xtol, gtol,
                  outer_rtol. None: its defaults (ftol, gtol above are the L-BFGS-B ones).
    conc_starts : estimated Dirichlet-multinomial concentrations (least_squares, backend jax; least_squares_fit
                  conc_start): one dict {'ngs': A0, 'maldi': A_M0} per start (same order as the starts) or one dict for
                  all. Default: calibr_setup['conc_fit'] = {'ngs': True, ...} estimates these from the current A of
                  calibr_setup in every start. All costs are then the full -2 log L; the A of the best start is
                  written into calibr_setup (and the setup given to this function) at the end.
    start_points: additional full start vectors (e.g. Latin hypercube points, see
                  multistart_optimization); start 0 is param_init, then the jittered starts.
    backend     : 'numpy' (finite-difference derivatives, as before) or 'jax' (exact gradient / Jacobian by
                  automatic differentiation, jax_backend.py; much faster, ODE solved more accurately). With
                  'jax' the starts run in n_jobs separate processes ('spawn'), each single-threaded.
    fixed_values: {index: value}: these parameters are held at value (also outside their bounds,
                  e.g. 0 for a non-identifiable k_ij) and only the others are refined; the returned
                  vector contains the fixed values. See apply_fixed_values.
    checkpoint_func: called as checkpoint_func(param, cost, start, n_done, n_total) whenever a finished
                  start is better than the start cost and all starts finished before, e.g. to save the best
                  result before the slowest starts are done. Default (with history_file and several starts):
                  writes <history_file>_best.json (param_ode, cost, start, starts_done). Together with the
                  per-start histories, which are written live, nothing is lost if the run is interrupted
                  (best_from_history).
    Stopping long runs early (the best point found so far is always kept):
    max_minutes : time limit per start; a start that reaches it stops and returns its best point.
    stop_file   : if this file exists, every running start stops at its next iteration (Jacobian) and the
                  run finishes normally with the best points so far; e.g. touch <history_file>.stop while it
                  runs. 'auto' (default): <history_file without .csv>.stop (None without history_file).
                  The file is removed at the beginning of the next run.
    slow_factor : stop a start that runs longer than slow_factor times the median duration of the finished starts,
                  once at least max(5, a third) of the starts have finished (it returns its best point; parallel runs
                  only). None: the environment variable MDFM_SLOW_START_FACTOR (unset or 0: off). In the paper fits the
                  best start never needed more than 1.8 times the median number of Jacobians, while the slowest start
                  took 15 (4 species) to 28 (8 species) times the median time, so 5 stops only the tail.
    hopeless    : (time_factor, rate_factor, cost_margin): stop a running start that is hopeless, i.e. all of
                  - it runs longer than time_factor x the median duration of the finished starts,
                  - its iteration rate (iterations per minute so far) is below rate_factor x the median rate of the
                    finished starts (it is stuck in a region where every iteration is very expensive),
                  - its current cost is more than cost_margin above the best finished start (a start that has not
                    finished a single iteration has no cost yet: it is stopped after 2 x time_factor x the median);
                  needs at least 3 starts and max(3, a third of them) finished (also the 5-start refinement), the
                  live histories (<history_file>_start<r>.csv) and parallel starts. None: the environment variable
                  MDFM_HOPELESS_START = 'time_factor,rate_factor,cost_margin' (unset or empty: off). Check on all
                  40 C1/C2 fits (4 Dec 2026) with (2, 0.05, -): 165 starts stopped, none of them ended within 10 of
                  the best cost (near-best starts had rates >= 0.07 x median); 17 % less core time (8 species: 26 %).
    n_agree     : stop the remaining starts as soon as n_agree finished starts reach the best cost within
                  agree_rtol (relative); the starts still running are dropped (their histories are in
                  <history_file>_start<r>.csv). None: wait for all starts.

    Only free parameters (lower bound < upper bound) are optimized; fixed ones (e.g. the
    diagonal k_ii = 0 or predefined S entries) stay at their value.
    n_restarts > 1 adds starts from random perturbations of param_init (jitter_frac times the
    bound width); the best result is kept. Start 0 is always param_init itself.
    maxfun      : max. number of cost evaluations per start. The gradient is computed by finite
                  differences (one evaluation per free parameter), so scipy's default of 15000 stops
                  a 74-parameter fit after ~170 iterations. Default None: 2*(n_free+1)*maxiter, i.e.
                  maxiter is the effective limit.
    n_jobs      : number of processes (-1 = all CPU cores).
                  n_jobs <= n_restarts: the starts run in parallel, one start per process.
                  n_jobs >  n_restarts: the starts run one after another and each uses n_jobs
                  processes for its finite-difference gradient (n_free + 1 cost evaluations
                  per iteration), which keeps all cores busy even for a single start.
    The cost of every iteration of the best run is written to history_file (columns as in
    optimization_history1.csv); the history of every start is written to
    <history_file>_start<r>.csv when n_restarts > 1.
    Returns (param_opt, cost_opt). The local result is only accepted if it is not worse
    than param_init.
    """
    param_init = np.asarray(param_init, dtype=float)
    if backend == 'jax':  # same (more accurate) solver for start cost, fits and result
        from .cost_function import cost_withS, cost_direct
        from .jax_backend import cost_withS_jax, cost_direct_jax
        if cost_func is cost_withS:
            cost_func = cost_withS_jax
        elif cost_func is cost_direct:
            cost_func = cost_direct_jax
    setup_given = calibr_setup
    if fixed_values:
        calibr_setup = apply_fixed_values(calibr_setup, fixed_values)
    if conc_starts is None and calibr_setup.get('conc_fit'):
        from .least_squares_fit import _CONC_KEY
        conc_starts = {k: float(calibr_setup[_CONC_KEY[k]][1]) for k, on in calibr_setup['conc_fit'].items() if on}
    bnds = calibr_setup['param_bnds']
    lo = np.array([b[0] for b in bnds], dtype=float)
    hi = np.array([b[1] for b in bnds], dtype=float)
    param_init = np.clip(param_init, lo, hi)
    free = np.where(hi > lo)[0]
    rng = np.random.default_rng(seed)
    objective = _LocalObjective(cost_func, param_init, free, calibr_setup, jac_spasity)

    cost_init = objective(param_init[free])
    if conc_starts and not calibr_setup.get('conc_profiled'):   # full -2 log L at the start point, current A
        from .jax_backend import jax_cost_for
        from .least_squares_fit import dm_offset
        kinds0 = [k for k, v in (conc_starts if isinstance(conc_starts, dict) else conc_starts[0]).items() if v is not None]
        jc0 = jax_cost_for(calibr_setup)
        conc_init = {k: jc0.concentration(k) for k in kinds0}   # A of cost_init (kept if no start improves on it)
        cost_init += dm_offset(jc0, param_init, kinds0)
    print(f'Local optimization: start cost = {cost_init:.10g} ({len(free)} free parameters)', flush=True)

    starts = [param_init[free]]
    for _ in range(max(0, n_restarts - 1)):
        z = param_init[free] + rng.normal(0., jitter_frac, size=len(free)) * (hi[free] - lo[free])
        starts.append(np.clip(z, lo[free], hi[free]))
    for xs in (start_points or []):
        starts.append(np.clip(np.asarray(xs, dtype=float)[free], lo[free], hi[free]))

    bounds = list(zip(lo[free], hi[free]))
    if method == 'least_squares':
        options = {'method': 'least_squares', 'maxiter': maxiter, 'residual_func': residual_func,
                   'log_scale': log_scale, 'max_outer': max_outer, 'backend': backend, 'ls_tol': ls_tol}
        if conc_starts:
            if backend != 'jax':
                raise ValueError('estimated A (conc_starts) needs backend jax')
            options['conc_starts'] = (list(conc_starts) if not isinstance(conc_starts, dict)
                                      else [dict(conc_starts)] * len(starts))
            if len(options['conc_starts']) != len(starts):
                raise ValueError(f"conc_starts: {len(options['conc_starts'])} entries for {len(starts)} starts")
        print(f'Local optimization method: least_squares (trust-region reflective, reweighted, '
              f'log_scale={log_scale})', flush=True)
    elif method == 'L-BFGS-B':
        if conc_starts:
            raise ValueError("estimated A (conc_starts) needs method 'least_squares'")
        if maxfun is None:
            maxfun = 2 * (len(free) + 1) * maxiter
        options = {'maxiter': maxiter, 'maxfun': maxfun, 'ftol': ftol, 'gtol': gtol, 'backend': backend}
    else:
        raise ValueError("method must be 'L-BFGS-B' or 'least_squares'")
    if n_jobs is None or n_jobs == 0:
        n_jobs = 1
    if n_jobs < 0:
        n_jobs = os.cpu_count() or 1
    grad_jobs = n_jobs if n_jobs > len(starts) and backend != 'jax' else 1
    if history_file:
        os.makedirs(os.path.dirname(history_file) or '.', exist_ok=True)
    base, ext = os.path.splitext(history_file) if history_file else (None, None)
    live = (lambda r: f'{base}_start{r}{ext}') if history_file and len(starts) > 1 else (lambda r: None)
    if stop_file == 'auto':
        stop_file = f'{base}.stop' if history_file else None
    if stop_file and os.path.exists(stop_file):
        os.remove(stop_file)  # left over from an earlier run
    if slow_factor is None:
        slow_factor = float(os.environ.get('MDFM_SLOW_START_FACTOR', 0) or 0)
    if hopeless is None:
        env = os.environ.get('MDFM_HOPELESS_START', '').strip()
        hopeless = tuple(float(v) for v in env.split(',')) if env else None
    if hopeless is not None and len(hopeless) != 3:
        raise ValueError('hopeless must be (time_factor, rate_factor, cost_margin)')
    if not history_file:
        hopeless = None   # needs the live histories of the starts
    slow_dir = None
    if (slow_factor and len(starts) >= 6) or (hopeless and len(starts) >= 3):
        import tempfile
        slow_dir = tempfile.mkdtemp(prefix='mdfm_starts_', dir=os.path.dirname(history_file) if history_file else None)
    timing_file = f'{base}_timing.csv' if history_file else None
    if timing_file:
        with open(timing_file, 'w') as fh:
            fh.write('start,t_start,t_end,minutes,iterations,cost_evals,cost,success,stopped,pid,cpu_affinity,n_threads\n')
    t_run0 = time.time()
    options = dict(options, max_minutes=max_minutes, stop_file=stop_file, slow_dir=slow_dir, timing_file=timing_file)
    if stop_file:
        print(f'To stop all starts (keeping their best points): touch {stop_file}', flush=True)
    tasks = [(r, objective, z0, bounds, options, print_every, grad_jobs, live(r)) for r, z0 in enumerate(starts)]
    if checkpoint_func is None and history_file and len(starts) > 1:
        def checkpoint_func(param, cost, r, n_done, n_total):
            """Default: best finished start so far into <history_file>_best.json."""
            with open(f'{base}_best.json', 'w') as fh:
                json.dump({'param_ode': [float(p) for p in param], 'cost': float(cost), 'start': int(r),
                           'starts_done': f'{n_done}/{n_total}'}, fh, indent=1)
            print(f'  start {r} done ({n_done}/{n_total}): new best cost {cost:.10g} saved to {base}_best.json',
                  flush=True)

    best = [cost_init, None]
    results = []

    def _collect(it):
        """Gather the results as the starts finish; checkpoint every new best."""
        for res in it:
            results.append(res)
            r, z, c = res[0], res[1], res[2]
            finished_at[r] = time.time()
            n_iter_of[r] = len(res[4])
            if c < best[0]:
                best[:] = [c, r]
                if checkpoint_func is not None:
                    checkpoint_func(objective.full(z), c, r, len(results), len(tasks))
            if n_agree and len(results) < len(tasks):
                n_ok = sum(res_[2] - best[0] <= agree_rtol * max(1., abs(best[0])) for res_ in results)
                if n_ok >= n_agree:
                    print(f'{n_ok} starts agree on the best cost {best[0]:.10g} (n_agree = {n_agree}): '
                          f'the {len(tasks) - len(results)} remaining starts are stopped', flush=True)
                    break

    n_proc = 1 if grad_jobs > 1 else min(n_jobs, len(tasks))
    finished_at = {}   # start -> time its result arrived (slow_factor / hopeless watcher)
    n_iter_of = {}     # start -> number of iterations (history entries) of the finished start
    watcher_done = None
    if slow_dir and n_proc > 1:
        import threading
        watcher_done = threading.Event()

        def _live_progress(r):
            """(iterations so far, current cost) of a running start from its live history (None if unknown)."""
            f = live(r)
            try:
                with open(f) as fh:
                    lines = fh.read().strip().splitlines()
                return (len(lines) - 1, float(lines[-1].rsplit(',', 1)[1])) if len(lines) > 1 else (0, None)
            except (OSError, ValueError, TypeError, IndexError):
                return None

        def _watch():
            """Every 20 s: stop the running starts that exceed slow_factor times the median duration of the finished
            starts (once max(5, a third) have finished; >= 6 starts), and the hopeless ones (see hopeless)."""
            stopped = set()
            while not watcher_done.wait(20.):
                t0 = {}
                for f in os.listdir(slow_dir):
                    if f.endswith('.t0'):
                        try:
                            t0[int(f[:-3])] = float(open(os.path.join(slow_dir, f)).read())
                        except (OSError, ValueError):
                            pass
                fin = [r for r in list(finished_at) if r in t0]
                done = [finished_at[r] - t0[r] for r in fin]
                now = time.time()
                running = [r for r in t0 if r not in finished_at and r not in stopped]
                if slow_factor and len(tasks) >= 6 and len(done) >= max(5, len(tasks) // 3):
                    limit = slow_factor * float(np.median(done))
                    for r in running:
                        if now - t0[r] > limit:
                            reason = f'much slower than the finished starts (slow_factor {slow_factor:g})'
                            with open(os.path.join(slow_dir, f'{r}.stop'), 'w') as fh:
                                fh.write(reason)
                            stopped.add(r)
                            print(f'  [start {r}] running {(now - t0[r]) / 60.:.1f} min > {slow_factor:g} x median of '
                                  f'the finished starts ({np.median(done) / 60.:.1f} min): stopped, best point kept',
                                  flush=True)
                if hopeless and len(done) >= max(3, len(tasks) // 3):
                    k_time, k_rate, margin = hopeless
                    med = float(np.median(done))
                    rates = [n_iter_of[r] / max(finished_at[r] - t0[r], 1e-3) for r in fin if r in n_iter_of]
                    if not rates:
                        continue
                    med_rate = float(np.median(rates))
                    for r in running:
                        if r in stopped or now - t0[r] <= k_time * med:
                            continue
                        prog = _live_progress(r)
                        if prog is None:
                            continue
                        n_it, c_now = prog
                        rate = n_it / (now - t0[r])
                        if rate >= k_rate * med_rate:
                            continue
                        if c_now is None:   # not even one iteration done: stuck in its first Jacobian; be more patient
                            if now - t0[r] <= 2. * k_time * med:
                                continue
                            reason = (f'hopeless: no iteration finished in {(now - t0[r]) / 60.:.1f} min '
                                      f'(> {2. * k_time:g} x median start)')
                        elif c_now - best[0] > margin:
                            reason = (f'hopeless: {n_it} iterations in {(now - t0[r]) / 60.:.1f} min '
                                      f'(rate {rate / med_rate:.3f} x median), cost {c_now:.6g} vs best {best[0]:.6g}')
                        else:
                            continue
                        with open(os.path.join(slow_dir, f'{r}.stop'), 'w') as fh:
                            fh.write(reason)
                        stopped.add(r)
                        print(f'  [start {r}] {reason}: stopped, best point kept', flush=True)
        threading.Thread(target=_watch, daemon=True).start()
    if n_proc > 1:
        print(f'Running {len(tasks)} local optimizations in {n_proc} parallel processes', flush=True)
        if backend == 'jax':  # JAX does not survive fork: fresh single-threaded processes
            ctx = mp.get_context('spawn')
            with ctx.Pool(processes=n_proc, initializer=jax_worker_init) as pool:
                _collect(pool.imap_unordered(_local_run, tasks))
        else:
            with mp.Pool(processes=n_proc, initializer=die_with_parent) as pool:
                _collect(pool.imap_unordered(_local_run, tasks))
    else:
        if grad_jobs > 1:
            print(f'Running {len(tasks)} local optimization(s) one after another, each with a parallel '
                  f'gradient in {grad_jobs} processes', flush=True)
        _collect(_local_run(t) for t in tasks)
    if watcher_done is not None:
        watcher_done.set()
    if slow_dir:
        import shutil
        shutil.rmtree(slow_dir, ignore_errors=True)
    results.sort(key=lambda res: res[0])
    if timing_file:   # run summary next to the per-start lines
        try:
            import pandas as pd
            st = pd.read_csv(timing_file)
            m = st['minutes'].to_numpy(float)
            summary = {'wall_minutes': (time.time() - t_run0) / 60., 'n_starts': len(tasks),
                       'n_finished': len(results), 'n_processes': int(n_proc), 'n_free': int(len(free)),
                       'backend': backend, 'method': method, 'slow_factor': slow_factor,
                       'hopeless': list(hopeless) if hopeless else None,
                       'n_stopped': int((st['stopped'].fillna('') != '').sum()),
                       'start_minutes_median': float(np.median(m)) if len(m) else None,
                       'start_minutes_max': float(m.max()) if len(m) else None,
                       'start_minutes_sum': float(m.sum()),
                       'iterations_median': float(np.median(st['iterations'])) if len(m) else None,
                       'cpu_count': os.cpu_count(), 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}
            if 'pid' in st:   # workers: distinct processes and cores used, threads per worker
                summary['n_worker_processes'] = int(st['pid'].nunique())
                cores = sorted({int(c) for a in st['cpu_affinity'].dropna().astype(str) for c in a.split(';') if c})
                summary['worker_cores'] = cores
                summary['worker_pinned'] = bool(st['cpu_affinity'].dropna().astype(str).str.count(';').max() == 0)
                summary['worker_threads_median'] = float(st['n_threads'].median())
            from ..tools.run_info import run_info
            summary['run_info'] = run_info()   # machine, thread settings, JAX devices / GPU, versions, command
            with open(f'{base}_timing.json', 'w') as fh:
                json.dump(summary, fh, indent=1)
            print(f"Run time: {summary['wall_minutes']:.1f} min wall clock, {len(tasks)} starts in {n_proc} "
                  f"processes, median start {summary['start_minutes_median']:.1f} min, "
                  f"{summary['n_stopped']} stopped early", flush=True)
        except Exception as e:   # timing must never break a fit
            print(f'Run time summary not written: {e}', flush=True)

    def _write_history(fname, history):
        """Write a local optimization run's parameter and cost history to CSV."""
        with open(fname, 'w') as fh:
            fh.write(_history_header(len(param_init)))
            for it, (x, c) in enumerate(history, 1):
                fh.write(f'{it},' + ''.join(f'{p},' for p in x) + f'{c}\n')

    if len(results) > 1:
        print('Local optimization summary (sorted by cost):', flush=True)
        c_min = min(res[2] for res in results)
        tol = 1e-6 * max(1., abs(c_min))
        for res in sorted(results, key=lambda res: res[2]):
            r, c, ok = res[0], res[2], res[3]
            ctx = ''.join(f', A {k} = {v:.6g}' for k, v in (res[5] or {}).items() if k != 'offset') if len(res) > 5 else ''
            print(f'  start {r}: cost = {c:.10g}, success = {ok}{ctx}{"  <- best" if c - c_min <= tol else ""}', flush=True)
        n_best = sum(res[2] - c_min <= tol for res in results)
        print(f'  {n_best} of {len(results)} starts reached the best cost '
              f'({"several starts agree" if n_best > 1 else "only one start: run more starts to be sure"})',
              flush=True)

    res_best = min(results, key=lambda res: res[2])
    r_best, z_best, c_best, history_best = res_best[0], res_best[1], res_best[2], res_best[4]
    conc_best = res_best[5] if len(res_best) > 5 else None
    if history_file:
        _write_history(history_file, history_best)

    if conc_starts:   # A of the returned point into the setup (also the one given, if fixed values made a copy)
        from .least_squares_fit import _CONC_KEY
        from .jax_backend import jax_cost_for
        if c_best > cost_init:   # initial point kept: its A, the A of the setup at the start (the A of cost_init)
            conc_best = dict(conc_init) if not calibr_setup.get('conc_profiled') else {}
        for k, v in (conc_best or {}).items():
            if k == 'offset':
                continue
            for s in {id(calibr_setup): calibr_setup, id(setup_given): setup_given}.values():
                s[_CONC_KEY[k]] = (s[_CONC_KEY[k]][0], float(v))
        jax_cost_for(calibr_setup)   # syncs A
        global last_concentration
        last_concentration = {k: float(v) for k, v in (conc_best or {}).items() if k != 'offset'}
        print('Estimated concentration(s) of the result: ' + ', '.join(f'{k} A = {v:.6g}' for k, v in last_concentration.items()),
              flush=True)
    if c_best > cost_init:
        print('Local optimization did not improve the cost; keeping the initial parameters.', flush=True)
        return param_init, cost_init
    print(f'Local optimization: cost {cost_init:.10g} -> {c_best:.10g} (best start: {r_best})', flush=True)
    return objective.full(z_best), c_best


def multistart_optimization(cost_func, calibr_setup, n_starts=20, seed=0, extra_starts=None, method='least_squares',
                            maxiter=200, n_jobs=1, history_file=output_file_local, log_scale='auto', **kwargs):
    """
    Global search by many local fits from Latin hypercube start points over the bounds
    (log10 for wide positive ranges, as in the least-squares fit). Alternative or addition to
    differential evolution for many parameters (6-10 species).

    n_starts     : number of Latin hypercube start points
    extra_starts : further full start vectors, e.g. [differential evolution result]; they come first
    method       : local method, see local_optimization
    n_jobs       : processes; with n_jobs <= number of starts, the starts run in parallel
    Other keyword arguments go to local_optimization. Returns (param_opt, cost_opt).
    """
    from .least_squares_fit import latin_hypercube_starts, _CONC_KEY
    lhs = latin_hypercube_starts(calibr_setup['param_bnds'], n_starts, seed=seed, log_scale=log_scale)
    starts = [np.asarray(x, dtype=float) for x in (extra_starts or [])] + lhs
    kinds = [k for k, on in (calibr_setup.get('conc_fit') or {}).items() if on]
    if kinds and 'conc_starts' not in kwargs:
        # estimated A: part of the multistart, start values Latin hypercube in log10 A over calibr_setup['conc_start_log10']
        # (default 1 ... 5), its own stratification per concentration; the given extra starts use the current A
        lo, hi = calibr_setup.get('conc_start_log10', (1., 5.))
        rng = np.random.default_rng(seed + 7919)
        draws = {k: 10. ** (lo + (hi - lo) * (rng.permutation(n_starts) + rng.random(n_starts)) / n_starts) for k in kinds}
        kwargs['conc_starts'] = ([{k: float(calibr_setup[_CONC_KEY[k]][1]) for k in kinds}] * len(extra_starts or [])
                                 + [{k: float(draws[k][i]) for k in kinds} for i in range(n_starts)])
        print('Multistart: estimated ' + ', '.join(f'A {k}' for k in kinds) + f' start values Latin hypercube in '
              f'log10 [{lo:g}, {hi:g}]', flush=True)
    print(f'Multistart: {len(starts)} starts ({len(extra_starts or [])} given, {n_starts} Latin hypercube), '
          f'local method {method}', flush=True)
    return local_optimization(cost_func, starts[0], calibr_setup, maxiter=maxiter, n_restarts=1, seed=seed,
                              history_file=history_file, n_jobs=n_jobs, method=method, log_scale=log_scale,
                              start_points=starts[1:], **kwargs)


def calculate_model_params_direct_local(ll_func, dfs, calibr_setup, rnd_seed=8097):
    """Fit model parameters with a direct local L-BFGS-B optimization."""
    # Use local optimization function
    #np.random.seed(rnd_seed)
    #calibr_setup['param_0'] = [np.random.uniform(*bnd) for bnd in calibr_setup['param_bnds']]
    #calibr_setup['param_0'] += np.random.lognormal(0, .01, size=len(calibr_setup['param_0']))
    data_array = extract_observables_from_df(dfs)
    optim_output = minimize(ll_func, calibr_setup['param_0'], args=(dfs, data_array, calibr_setup['model'],
                                                                    calibr_setup['s_x'], calibr_setup['T_x'],
                                                                    calibr_setup['n_x']),
                            method='L-BFGS-B', tol=1e2, options={'maxiter':15, 'disp': False})#, bounds=calibr_setup['param_bnds'])
    return optim_output.x, optim_output.fun


def calculate_prediction(cost_func, calibr_setup):
    """Optimize prediction parameters and return the best vector and objective value."""
    jac_spasity = mdl.jacobian_sparsity(np.shape(calibr_setup['dfs'][1])[0])
    with open(output_file_predict, "w") as f:
        output = "iteration,"
        for i in range(len(calibr_setup['param_bnds'])):
            output += f"p{i},"
        f.write(output+"cost\n")
    data_array = extract_observables_from_df(calibr_setup['dfs'])
    calibr_setup['data_array'] = data_array
    optim_output = optimization_func_prediction(cost_func, calibr_setup['param_bnds'], args=(calibr_setup, jac_spasity),
                                     workers=calibr_setup['workers'])
    return optim_output.x, optim_output.fun


# Parameter estimation using minimizstion of the negative log-likelihood function (func)
def optimization_func(func, bnds, args=(), workers=1, maxiter=1000):
    """Run differential evolution with the calibration search settings."""
    return differential_evolution(func, args=args, tol=1e-6, atol=1e-6, maxiter=maxiter, mutation=(0.3, 1.9), recombination=0.7, popsize=30,
                                  bounds=bnds, init='latinhypercube', disp=True, polish=False, updating='deferred', workers=workers,
                                  strategy='randtobest1bin', callback=_callback_ll) #init='sobol'

def optimization_func_prediction(func, bnds, args=(), workers=1):
    """Run differential evolution with the prediction search settings."""
    return differential_evolution(func, args=args, tol=1e-3, atol=1e-3, maxiter=300, mutation=(0.3, 1.9), recombination=0.7, popsize=30,
                                  bounds=bnds, init='latinhypercube', disp=True, polish=False, updating='deferred', workers=workers,
                                  strategy='randtobest1bin', callback=_callback_ll_predict) #init='sobol'

def _callback_ll(intermediate_result):
    """Saves the best solution and functoin value at each iteration."""
    optimization_history.append((intermediate_result.x.copy(), intermediate_result.fun.copy()))  # Save a copy of x to avoid overwriting
    with open(output_file, "a") as f:
        output = f"{len(optimization_history)},"
        for p in intermediate_result.x:
            output += f"{p},"
        f.write(output+f"{intermediate_result.fun}\n")


def _callback_ll_predict(intermediate_result):
    """Saves the best solution and functoin value at each iteration."""
    optimization_history.append((intermediate_result.x.copy(), intermediate_result.fun.copy()))  # Save a copy of x to avoid overwriting
    with open(output_file_predict, "a") as f:                                                       
        output = f"{len(optimization_history)},"
        for p in intermediate_result.x:
            output += f"{p},"
        f.write(output+f"{intermediate_result.fun}\n")


############################## Try: 2 step global optimization ###################################
def calculate_model_params_direct_2steps(ll_func, dfs, calibr_setup):
    """Run a two-stage global parameter search, seeding the second stage from the first."""
    jac_spasity = mdl.jacobian_sparsity(np.shape(dfs[1])[0])
    with open(output_file, "w") as f:
        output = "iteration,"
        for i in range(len(calibr_setup['param_bnds'])):
            output += f"p{i},"
        f.write(output+"cost\n")

    data_array = extract_observables_from_df(dfs[:-1])
    calibr_setup['data_arr'] = data_array
    solver1 = optimization_func_1step(ll_func, calibr_setup['param_bnds'], args=(calibr_setup, jac_spasity),
                                            workers=calibr_setup['workers'])
    solver1.solve()
    with open(output_file2, "w") as f:
        output = "iteration,"
        for i in range(len(calibr_setup['param_bnds'])):
            output += f"p{i},"
        f.write(output+"cost\n")
    
    optim_output2 = optimization_func_2step(ll_func, calibr_setup['param_bnds'], init=solver1.population, args=(dfs, data_array, calibr_setup['model'], calibr_setup['s_x'],
                                                                                calibr_setup['T_x'], jac_spasity),
                                            workers=calibr_setup['workers'])
    return optim_output2.x, optim_output2.fun

def optimization_func_1step(func, bnds, args=(), workers=1):
    """Create a first-stage differential-evolution solver for parameter fitting."""
    return DifferentialEvolutionSolver(func, args=args, tol=1e-2, atol=1e-3, maxiter=500, mutation=(1., 1.9), recombination=0.7, popsize=35,
                                  bounds=bnds, init='latinhypercube', disp=True, polish=False, updating='deferred', workers=workers,
                                  callback=_callback_ll, strategy='randtobest1bin') #init='sobol'

def optimization_func_2step(func, bnds, init=None, args=(), workers=1):
    """Run the second differential-evolution stage using an optional initial population."""
    return differential_evolution(func, args=args, tol=1e-5, atol=1e-6, maxiter=1000, mutation=(0.3, 1.5), recombination=0.7, popsize=35,
                                  bounds=bnds, init=init, disp=True, polish=False, updating='deferred', workers=workers,
                                  callback=_callback_ll2, strategy='best1bin') #init='sobol'
       
def _callback_ll2(intermediate_result):
    """Saves the best solution and function value at each iteration."""
    optimization_history.append((intermediate_result.x.copy(), intermediate_result.fun.copy()))  # Save a copy of x to avoid overwriting
    #print(f"Iteration {len(optimization_history)}: x = {intermediate_result.x}, f(x) = {intermediate_result.fun}")
    with open(output_file2, "a") as f:
        output = f"{len(optimization_history)},"
        for p in intermediate_result.x:
            output += f"{p},"
        f.write(output+f"{intermediate_result.fun}\n") 