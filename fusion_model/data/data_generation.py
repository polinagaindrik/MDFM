#!/usr/bin/env python3
import numpy as np
import fusion_model.model as mdl
import fusion_model.tools.dataframe_functions as dtf

def generate_data_dfs(model, t, param, x0, temps, n_cl, n_traj=1, jac_func=None, media=['media1', 'media2'], exp_start_offset=0, **kwargs):
    """Generate and combine synthetic observation tables for several temperatures."""
    df_platecount, df_maldi, df_ngs, df_real, df_fullx = [], [], [], [], []
    for j, temp in enumerate(temps):
        exp_start = exp_start_offset + 1 + j #1+n_traj*j
        if jac_func is not None:
            jac = jac_func#lambda t, x: jac_func(t, x, param[:n_cl*(3+n_cl)+1], x0, [[temp], n_cl])
        else:
            jac = None
        df_platecount0, df_maldi0, df_ngs0, df_realx0, df_fullx0 = generate_insilico_df(model, t, param, x0[j], [[temp], n_cl, media], n_traj=n_traj,
                                                                                  exp_start_num=exp_start, jac=jac, **kwargs)
        df_platecount.append(df_platecount0)
        df_maldi.append(df_maldi0)
        df_ngs.append(df_ngs0)
        df_real.append(df_realx0)
        df_fullx.append(df_fullx0)
    df_platecount, df_maldi, df_ngs, df_real, df_fullx = [dtf.merge_dfs(df) for df in [df_platecount, df_maldi, df_ngs, df_real, df_fullx]]
    df_maldi = df_maldi.reindex(sorted(df_maldi.columns), axis=1)
    return df_platecount, df_maldi, df_ngs, df_real, df_fullx


def generate_insilico_df(model, t, param, x0, const,  n_traj=1, exp_start_num=1, n_states=2, jac=None, **kwargs):
    """Simulate trajectories and return their plate counts, MALDI, NGS, state, and count tables."""
    n_cl = const[1]
    x0 = np.asarray(x0, dtype=float)
    if model  == mdl.fusion_model_linear:
        param_ode = np.asarray(param[:n_cl*(3+n_cl)+1])
    else:
        param_ode = np.asarray(param[:n_cl*(4+n_cl)+2])
    x = mdl.model_ODE_solution(model, t, param_ode, x0, const)#, jac=jac)
    count = mdl.get_bacterial_count(x, const[1], n_states)
    create_df = [dtf.create_df_platecount, dtf.create_df_maldi, dtf.create_df_ngs, dtf.create_df_x]
    obss = [mdl.observable_platecount, mdl.observable_MALDI, mdl.observable_NGS, mdl.observable_x]

    bacteria_name = [f'Bacteria_{i:02d}' for i in range(const[1])]
    df_ode = dtf.merge_dfs([dtf.create_df_fullx(t, x, [f'V{j+exp_start_num:02d}','M1',f'{int(const[0][0]):02d}C'], bacteria_name, stds=0.)
               for j in range(n_traj)])
    return [
        dtf.merge_dfs([insilico_traj_dataframe(t, count, param, x0, const, df_func, bacteria_name,
                                               obs_func=obs, name_part=[f'V{j+exp_start_num:02d}','M1',f'{int(const[0][0]):02d}C'], **kwargs)
                   for j in range(n_traj)])
        for df_func, obs in zip(create_df, obss)
    ] +  [df_ode]


def insilico_traj_dataframe(t, n, param, x0, const, create_df_func, bact_name, name_part=[''], obs_func=None,
                            noise=.0, rel_noise=.0, maldi_n=None, platecount_log10_sd=None, ngs_dm=None):
    """Generate one synthetic observation table, optionally applying an observation model and noise.
    maldi_n: None: MALDI proportions with Gaussian noise (rel_noise * p + noise) like the other observables;
    integer N: MALDI as identification of N colonies per plate (medium and time point), species counts
    ~ Multinomial(N, p), proportions = counts / N (rare species are often missed, as in real MALDI data).
    platecount_log10_sd: None: plate counts with Gaussian noise (rel_noise * y + noise); value sigma: Gaussian
    noise on log10 of the plate counts, log10(y_meas) = log10(y) + N(0, sigma^2) (e.g. 0.1 or 0.3 log10 units).
    ngs_dm: None: NGS proportions with Gaussian noise (rel_noise * p + noise); (N, A): NGS as N reads per sample
    (N a number, or {'pool': [...], 'seed': s} for one depth per sample drawn from the pool, see ngs_depth_for),
    species counts ~ Dirichlet-multinomial(N, A p), proportions = counts / N; A = concentration, smaller A = larger
    overdispersion, Var(counts / N) = p (1 - p) (N + A) / (N (1 + A))."""
    if obs_func is None:
        stds = rel_noise*n+noise
        observables = n + np.random.normal(0., stds, size=np.shape(n))
    else:
        if obs_func == mdl.observable_NGS:
            t_x =  param[-1*const[1]:]
            filt = t_x
        else:
            n_media = len(const[2])
            s_x = param[-(1+n_media)*const[1]:-1*const[1]]
            filt = s_x
        # Noise-free observables; the noise is applied once below, relative to the observables themselves.
        t, observables = obs_func(t, n, filt, x0, const, t, std=0.)
        if obs_func == mdl.observable_MALDI and maldi_n is not None:
            p = np.nan_to_num(observables)  # (media, species, times), proportions per medium and time
            counts = np.zeros_like(p)
            for m in range(p.shape[0]):
                for k in range(p.shape[2]):
                    if p[m, :, k].sum() > 0:
                        counts[m, :, k] = np.random.multinomial(int(maldi_n), p[m, :, k] / p[m, :, k].sum())
            stds = np.sqrt(p * (1 - p) / maldi_n)
            observables = counts / maldi_n
        elif obs_func == mdl.observable_platecount and platecount_log10_sd is not None:
            stds = observables * np.log(10.) * platecount_log10_sd  # in counts (error bars), from sigma on the log10 scale
            observables = observables * 10**np.random.normal(0., platecount_log10_sd, size=np.shape(observables))
        elif obs_func == mdl.observable_NGS and ngs_dm is not None:
            conc = float(ngs_dm[1])
            p = np.nan_to_num(observables)  # (species, times), proportions per time
            depth = np.array([ngs_depth_for(ngs_dm[0], name_part[0], tk) for tk in t], dtype=float)  # reads per sample
            spec = ngs_dm[0] if isinstance(ngs_dm[0], dict) else None
            if spec is not None:   # depth per sample: first the draws of the reference depth on the global stream
                # (discarded), so that all later draws (plate counts, MALDI of the next trajectories) are the same as
                # with the fixed depth spec['ref']; the NGS counts themselves come from a stream of their own
                for k in range(p.shape[1]):
                    present = p[:, k] > 0
                    if present.any():
                        shares = np.random.standard_gamma(conc * p[present, k] / p[present, k].sum())
                        np.random.multinomial(int(spec['ref']), shares / shares.sum())
                rng = np.random.default_rng([int(spec['seed']), int(str(name_part[0]).lstrip('V')), 7])
            counts = np.zeros_like(p)
            for k in range(p.shape[1]):
                present = p[:, k] > 0
                if present.any():
                    if spec is None:
                        shares = np.random.standard_gamma(conc * p[present, k] / p[present, k].sum())  # Dirichlet draw
                        counts[present, k] = np.random.multinomial(int(depth[k]), shares / shares.sum())
                    else:
                        shares = rng.standard_gamma(conc * p[present, k] / p[present, k].sum())
                        counts[present, k] = rng.multinomial(int(depth[k]), shares / shares.sum())
            stds = np.sqrt(p * (1 - p) * (depth + conc) / (depth * (1 + conc)))
            observables = counts / depth
        elif obs_func != mdl.observable_x:
            stds = rel_noise*observables+noise
            observables = observables + np.random.normal(0., stds, size=np.shape(observables))
        else:
            stds = 0.
        observables[observables<0.00] = 0
    return create_df_func(t, observables, name_part, bact_name, stds=stds, media=const[2])


def ngs_depth_for(spec, exp, day):
    """Reads of the NGS sample of experiment exp ('V01') on day `day` for a depth setting spec: a number (all samples
    the same depth) or {'pool': [depths], 'seed': s}: one depth drawn from the pool per sample, fixed by (s, experiment,
    day) and drawn from its own random stream, so the global noise stream (plate counts, MALDI, NGS sampling) is the
    same as with a fixed depth. With a pool, spec['ref'] is that fixed reference depth (e.g. 56000): its draws are
    made and discarded on the global stream, so plate counts and MALDI equal those of the fixed-depth data. The fit
    gets the same depths from this function (one N per composition)."""
    if not isinstance(spec, dict):
        return int(spec)
    key = [int(spec['seed']), int(str(exp).lstrip('V')), int(round(float(day) * 1000))]
    pool = spec['pool']
    return int(pool[np.random.default_rng(key).integers(len(pool))])


# The list of possible combinations of parameter combinations, 1D array of probabilities
def sample_parameter_from_distribution(param_flatten, prob_flatten, size=1):
    """Sample and return a parameter combination using its normalized probability weights."""
    if len(param_flatten) != 0:
        index_sampled = np.random.choice(np.linspace(0, len(prob_flatten)-1, len(prob_flatten), dtype=int), size=size, 
                                         p=prob_flatten/np.sum(prob_flatten))[0]
        return param_flatten[index_sampled]
    else:
        return param_flatten


# Generate measurement time points fro each trajectory (curve)
def generate_discrete_timepoints(time_bnds, n_times):
    """Choose and sort distinct integer-spaced measurement times within the bounds."""
    time = np.random.choice(np.linspace(time_bnds[0], time_bnds[1], int(time_bnds[1]-time_bnds[0]+1)),
                            size=(n_times), replace=False)
    return np.sort(time, axis=0)