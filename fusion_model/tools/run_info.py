"""
Computing environment of a run, stored next to its results (local_optimization, profile likelihoods, studies)
=============================================================================================================

run_info() returns a JSON-serializable dict: time, machine (host, CPU model, logical / physical cores, memory, load),
this process (pid, CPU affinity, number of threads), thread settings of the numerical libraries (OMP / OpenBLAS / MKL,
XLA_FLAGS, JAX_PLATFORMS), the MDFM settings (MDFM_*), JAX (version and devices, only if JAX is already imported, so
the call never starts JAX), GPUs present (nvidia-smi) and whether JAX uses one, Python / NumPy / SciPy versions, the
git commit of MDFM and the command line. write_run_info(path, **extra) writes it with extra entries (e.g. wall time).
Nothing here may fail a run: every item that cannot be read is None.
"""
import os
import sys
import json
import time
import platform
import subprocess


def _try(f, default=None):
    try:
        return f()
    except Exception:
        return default


def _cpu_model():
    with open('/proc/cpuinfo') as fh:
        for line in fh:
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    return platform.processor() or None


def _physical_cores():
    cores = set()
    with open('/proc/cpuinfo') as fh:
        phys = core = None
        for line in fh:
            if line.startswith('physical id'):
                phys = line.split(':')[1].strip()
            elif line.startswith('core id'):
                core = line.split(':')[1].strip()
            elif not line.strip() and core is not None:
                cores.add((phys, core)); phys = core = None
    return len(cores) or None


def _mem_total_gb():
    with open('/proc/meminfo') as fh:
        for line in fh:
            if line.startswith('MemTotal'):
                return round(int(line.split()[1]) / 1024**2, 1)


def _threads():
    with open('/proc/self/status') as fh:
        for line in fh:
            if line.startswith('Threads:'):
                return int(line.split()[1])


def _gpus():
    out = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                         capture_output=True, text=True, timeout=10)
    if out.returncode == 0:
        return [g.strip() for g in out.stdout.strip().splitlines() if g.strip()]
    out = subprocess.run(['lspci'], capture_output=True, text=True, timeout=10)   # nvidia-smi unusable (e.g. driver mismatch)
    return [l.split(': ', 1)[-1].strip() for l in out.stdout.splitlines()
            if ('VGA' in l or '3D controller' in l) and any(v in l for v in ('NVIDIA', 'AMD', 'ATI'))]


def _git_commit():
    d = os.path.dirname(os.path.abspath(__file__))
    out = subprocess.run(['git', '-C', d, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True, timeout=10)
    dirty = subprocess.run(['git', '-C', d, 'status', '--porcelain', '--untracked-files=no'], capture_output=True,
                           text=True, timeout=10)
    return out.stdout.strip() + ('+changes' if dirty.stdout.strip() else '') if out.returncode == 0 else None


def _jax():
    if 'jax' not in sys.modules:
        return None
    import jax
    devs = jax.devices()
    return {'version': jax.__version__, 'devices': [str(d) for d in devs],
            'platform': devs[0].platform if devs else None,
            'x64': bool(jax.config.read('jax_enable_x64'))}


def process_info():
    """pid, CPU affinity and threads of the calling process (cheap; e.g. per start of a multistart)."""
    aff = _try(lambda: sorted(os.sched_getaffinity(0)))
    return {'pid': os.getpid(), 'cpu_affinity': aff, 'n_cores_allowed': len(aff) if aff else None,
            'n_threads': _try(_threads)}


def run_info():
    """Computing environment of the calling process, see the module docstring."""
    env_keys = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'XLA_FLAGS', 'JAX_PLATFORMS',
                'CUDA_VISIBLE_DEVICES')
    jx = _try(_jax)
    info = {
        'time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'host': platform.node(),
        'os': platform.platform(),
        'cpu_model': _try(_cpu_model),
        'cpu_logical': os.cpu_count(),
        'cpu_physical': _try(_physical_cores),
        'memory_gb': _try(_mem_total_gb),
        'load_avg_1_5_15': _try(lambda: [round(v, 2) for v in os.getloadavg()]),
        'process': process_info(),
        'thread_env': {k: os.environ.get(k) for k in env_keys},
        'mdfm_env': {k: v for k, v in os.environ.items() if k.startswith('MDFM_')},
        'jax': jx,
        'gpus_present': _try(_gpus, []),
        'gpu_used': bool(jx and jx.get('platform') in ('gpu', 'cuda', 'rocm')),
        'python': platform.python_version(),
        'numpy': _try(lambda: __import__('numpy').__version__),
        'scipy': _try(lambda: __import__('scipy').__version__),
        'mdfm_commit': _try(_git_commit),
        'command': ' '.join(sys.argv),
    }
    return info


def write_run_info(path, **extra):
    """Write run_info() plus extra entries (e.g. wall_minutes, n_processes) to path (JSON); never raises."""
    try:
        d = dict(run_info(), **extra)
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as fh:
            json.dump(d, fh, indent=1, default=str)
        return d
    except Exception as e:
        print(f'run info not written to {path}: {e}', flush=True)
        return None
