import datetime
import json
import operator
from pathlib import Path
import random
import shutil

import numpy as np
import pandas as pd
from paretoset import paretoset
from scipy.stats import qmc
from tqdm import tqdm

from cavsim2d.constants import SOFTWARE_DIRECTORY
from cavsim2d.processes.eigenmode import run_eigenmode_parallel, run_eigenmode_s
from cavsim2d.processes.tune import (_resolve_suffixed_var, last_stage_result,
                                     normalize_cell_type_config, run_tune_parallel)
from cavsim2d.processes.wakefield import (get_wakefield_objectives_value, process_objectives,
                                          run_wakefield_parallel, run_wakefield_s)
from cavsim2d.utils.printing import done, error, info, set_verbose, suppress_errors, warning
from cavsim2d.solvers.solver_objects import DEFAULT_WAKEFIELD_CONFIG, merge_config
from cavsim2d.solvers.NGSolve.eigen_ngsolve import parse_polarisations
from cavsim2d.solvers.objectives import (SEP, parse_objective, read_objective_values,
                                         canonical_objective, objective_polarisations)
from cavsim2d.utils.config_validation import require

EIGENMODE_QOIS = {"Req", "freq [MHz]", "Epk/Eacc []", "Bpk/Eacc [mT/MV/m]", "R/Q [Ohm]", "G [Ohm]", "Q []"}

CONSTRAINT_OPS = {
    '>': operator.gt,
    '<': operator.lt,
    '>=': operator.ge,
    '<=': operator.le,
    '==': operator.eq,
}


def _resolve_opt_columns(var, cell_type, cav):
    """Model parameter slot(s) that an optimisation *bounds* variable drives.

    Usually one slot, resolved by the tuner's own :func:`_resolve_suffixed_var`
    (``A`` -> ``A_m`` via the tune ``cell_type``; an already-suffixed ``A_el``
    passes through). The end-cell alias ``X_e`` on a per-cell (elliptical-family)
    model fans out to **both** end cells tied to one value —
    ``A_e`` -> ``['A_el', 'A_er']`` — so a single optimisation variable keeps the
    two ends symmetric.
    """
    if getattr(cav, 'uses_cell_suffixes', False) and var.endswith('_e'):
        bare = var[:-2]
        _resolve_suffixed_var(f'{bare}_el', cell_type, cav)   # validates the bare name
        return [f'{bare}_el', f'{bare}_er']
    resolved = _resolve_suffixed_var(var, cell_type, cav)
    # A single cell has no mid-cell halves: it is built from its two end halves
    # (only its equator radius is the mid cell's), so a mid-cell variable must
    # move all three slots. Mapped to the mid-cell slot alone, it changed nothing,
    # and every candidate of a one-cell optimisation was the template itself.
    if (getattr(cav, 'uses_cell_suffixes', False) and getattr(cav, 'n_cells', 0) == 1
            and resolved.endswith('_m')):
        bare = resolved[:-2]
        return [f'{bare}_m', f'{bare}_el', f'{bare}_er']
    return [resolved]


def _uq_col_name(obj):
    """Return the UQ-adjusted column name for a given objective tuple (sense, name, [target])."""
    sense, name = obj[0], obj[1]
    if sense == 'min':
        return fr'E[{name}] + 6*std[{name}]'
    elif sense == 'max':
        return fr'E[{name}] - 6*std[{name}]'
    else:
        target = obj[2]
        return fr'|E[{name}] - {target}| + std[{name}]'


def _uq_robust_value(obj, expe, std):
    """Compute the robust (6-sigma shifted) value for UQ ranking."""
    sense = obj[0]
    if sense == 'min':
        return expe + 6 * std
    elif sense == 'max':
        return expe - 6 * std
    else:
        return np.abs(expe - obj[2]) + std


def compute_hypervolume(points, ref):
    """Compute the hypervolume dominated by a set of points w.r.t. a reference point.

    All objectives are assumed to be for minimisation. For 'max' objectives, negate
    the values before calling. Points that do not dominate the reference are ignored.

    Parameters
    ----------
    points : array-like, shape (n, d)
        Objective vectors of the Pareto front.
    ref : array-like, shape (d,)
        Reference point (must be worse than all Pareto points in every objective).

    Returns
    -------
    float
        Hypervolume indicator value.
    """
    points = np.asarray(points, dtype=float)
    ref = np.asarray(ref, dtype=float)

    if points.ndim == 1:
        points = points.reshape(1, -1)

    # Filter to points that dominate the reference in all objectives
    mask = np.all(points <= ref, axis=1)
    points = points[mask]

    if len(points) == 0:
        return 0.0

    d = points.shape[1]
    if d == 1:
        return float(ref[0] - np.min(points[:, 0]))

    if d == 2:
        return _hv_2d(points, ref)

    return _hv_recursive(points, ref)


def _hv_2d(points, ref):
    """O(n log n) hypervolume for 2 objectives."""
    # Sort by first objective ascending
    order = np.argsort(points[:, 0])
    pts = points[order]

    # Extract non-dominated subset (sweep for decreasing second objective)
    nd = []
    best_y = np.inf
    for p in pts:
        if p[1] < best_y:
            nd.append(p)
            best_y = p[1]

    # Sum vertical strips
    hv = 0.0
    for i in range(len(nd)):
        x_next = nd[i + 1][0] if i + 1 < len(nd) else ref[0]
        hv += (x_next - nd[i][0]) * (ref[1] - nd[i][1])
    return hv


def _hv_recursive(points, ref):
    """General hypervolume via recursive slicing on the last objective (HSO algorithm)."""
    n, d = points.shape

    if n == 0:
        return 0.0
    if d == 2:
        return _hv_2d(points, ref)
    if n == 1:
        return float(np.prod(ref - points[0]))

    # Sort by last objective ascending
    order = np.argsort(points[:, -1])
    pts = points[order]

    hv = 0.0
    for i in range(n):
        z_hi = pts[i + 1, -1] if i + 1 < n else ref[-1]
        height = z_hi - pts[i, -1]
        if height <= 0:
            continue
        # Points 0..i are active in this slice — project onto d-1 dimensions
        hv += height * _hv_recursive(pts[:i + 1, :-1], ref[:-1])

    return hv


class Optimisation:

    def __init__(self):
        self.poc = 0
        self.eigenmode_config = {}
        self.mid_cell = None
        self.wakefield_config = None
        self.tune_config = None
        self.hv_history = None
        self.hv_ref = None
        self.hv_tol = None
        self.hv_consecutive = None
        self.processes_count = None
        self.method = None
        self.mutation_factor = None
        self.crossover_factor = None
        self.elites_to_crossover = None
        self.chaos_factor = None
        self.tune_parameter = None
        self.uq_config = None
        self.constraints = []
        self.df = None
        self.df_global = None
        self.objs_dict = None
        self.constraints_dict = None
        self.cell_type = None
        self.bounds = None
        self.weights = None
        self.objective_vars = None
        self.objectives = None
        self.objectives_unprocessed = None
        self.ng_max = None
        self.tune_freq = None
        self.initial_points = None
        self.projectDir = None
        self.parentDir = None
        self.pareto_history = None
        self.optimisation_config = None
        self.mutation_sigma = None
        self.eta_sbx = None
        self.base_seed = None
        self.resume = False

    def run(self, cav, config, opt_solver=None):
        """Run the optimisation loop.

        Parameters
        ----------
        cav : Cavity
            Template cavity for spawning candidates.
        config : dict
            Optimisation configuration.
        opt_solver : OptimisationSolver, optional
            The solver object managing the output folder.
        """
        self.cav = cav
        self.opt_solver = opt_solver
        self.pareto_history = []
        self.optimisation_config = config
        self.parentDir = SOFTWARE_DIRECTORY
        self.projectDir = cav.projectDir

        # Global chattiness — default quiet so long optimisations only show
        # errors and the tqdm progress bar; set ``verbose: True`` to restore.
        set_verbose(config.get('verbose', False))

        # Resume support: only meaningful when an opt_solver (and therefore a
        # persistent folder) is provided. The base seed is saved inside the
        # config on disk, so a resumed run reproduces the same RNG sequence.
        self.resume = bool(config.get('resume', False))
        self.base_seed = config.get('seed', None)
        if self.base_seed is None:
            # Fall back to any sampler-level seed present in method config.
            _method_cfg = next(iter(config['method'].values()), None) \
                if isinstance(config.get('method'), dict) else None
            if isinstance(_method_cfg, dict):
                self.base_seed = _method_cfg.get('seed', None)
        if self.base_seed is not None:
            np.random.seed(int(self.base_seed))
            random.seed(int(self.base_seed))
        self.initial_points = config['initial_points']
        self.ng_max = config.get('no_of_generation', 100)
        self.hv_tol = config.get('hv_tol', 1e-9)
        self.hv_consecutive = config.get('hv_consecutive', 3)
        # Bounded Pareto archive + eps-progress stopping (replaces the unbounded archive
        # + moving-reference hypervolume that could never converge). ``archive_size`` caps
        # the elite set each generation via non-dominated sort + crowding distance
        # (NSGA-II style, None = unbounded/legacy); convergence is judged on the additive
        # eps-indicator between successive fronts (Pareto-compliant, reference-free, decays
        # monotonically to 0), with the hypervolume kept only as a logged quality metric
        # against a reference point fixed once from the first front.
        self.archive_size = config.get('archive_size', 100)
        self.eps_tol = config.get('eps_tol', 1e-4)
        self.eps_consecutive = config.get('eps_consecutive', self.hv_consecutive)
        self.eps_history = []
        self._prev_front_norm = None
        self._obj_norm = None            # fixed (lo, span) per objective, set on 1st front
        self.objectives_unprocessed = config['objectives']
        self.objectives, weights = process_objectives(config['objectives'])
        # Canonicalise eigenmode objective names ('1:freq [MHz]' -> 'dipole:freq [MHz]')
        # so the DataFrame columns and the uq.json keys agree. Wakefield objectives
        # (ZL/ZT) carry no polarisation and pass through untouched.
        self.objectives = [(o[0], canonical_objective(o[1]), *o[2:]) for o in self.objectives]
        self.objective_vars = [obj[1] for obj in self.objectives]
        if 'weights' in config:
            self.weights = config['weights']
            require(len(self.weights) == len(weights),
                    "Length of delta must be equal to the length of the variables. For impedance Z entries, one less than "
                    "the length of the interval list weights are needed. Eg. for ['min', 'ZL', [1, 2, 3]], two weights are required. ")
        else:
            self.weights = weights

        self.bounds = config['bounds']
        if 'constraints' in config:
            self.constraints = self.process_constraints(config['constraints'])
        self.processes_count = 1
        if 'processes' in config:
            require(config['processes'] > 0, 'Number of processes must be greater than zero!')
            require(isinstance(config['processes'], int), 'Number of processes must be integer!')
            self.processes_count = config['processes']

        self.method = config['method']
        self.mutation_factor = config['mutation_factor']
        self.crossover_factor = config['crossover_factor']
        self.elites_to_crossover = config['elites_for_crossover']
        self.chaos_factor = config['chaos_factor']

        # Mutation spread: fraction of variable range used as Gaussian sigma (default 5%)
        self.mutation_sigma = config.get('mutation_sigma', 0.05)
        # SBX distribution index: higher = offspring closer to parents (default 2)
        self.eta_sbx = config.get('eta_sbx', 2.0)

        self.tune_config = dict(config['tune_config'])
        tune_config_keys = self.tune_config.keys()
        require('freqs' in tune_config_keys, 'Please enter the target tune frequency.')

        # The tune stage(s) that hold each candidate at the target frequency. A
        # multi-cell elliptical-family cavity may omit 'cell_type' entirely: it then
        # defaults to the standard field-flat recipe — tune the mid cell's Req and
        # the end cells' L to the frequency, each cell independently (so flatness is
        # automatic even when both mid and end are optimised). Any cell_type the user
        # *does* give is used verbatim — single-stage, or multi-stage to override the
        # tuned variables, e.g. {'mid-cell': 'A', 'end-cell': 'L'}.
        has_ct = ('cell_type' in tune_config_keys
                  or ('parameters' in tune_config_keys and 'cell_types' in tune_config_keys))
        if has_ct:
            _ct_map = normalize_cell_type_config(self.tune_config)
        elif getattr(self.cav, 'uses_cell_suffixes', False) and (self.cav.n_cells or 1) >= 2:
            _ct_map = {'mid-cell': ['Req'], 'end-cell': ['L']}
        else:
            require(False, "Please enter 'cell_type' (dict) in tune_config, e.g. "
                           "{'mid-cell': 'Req'}.")

        # Order the stages mid-cell first: Req is shared across cells, so the mid
        # stage must set it before an end stage tunes L in that context.
        def _stage_rank(ct):
            n = ct.lower().replace('-', ' ').replace('_', ' ')
            return 0 if 'mid' in n else (1 if 'end' in n else 2)
        _ct_map = dict(sorted(_ct_map.items(), key=lambda kv: _stage_rank(kv[0])))
        self.tune_config['cell_type'] = _ct_map            # hand the ordered stages to the tuner
        self.tune_config.pop('parameters', None)
        self.tune_config.pop('cell_types', None)

        # The first cell type resolves bare bounds names (A -> A_m for 'mid-cell');
        # the last stage's variable labels the recorded tune column.
        self.cell_type = next(iter(_ct_map.keys()))
        self.tune_parameter = [v for vs in _ct_map.values() for v in vs][-1]

        # A pure end-cell tune keeps the mid cell fixed, so its dimensions must be
        # supplied; when the mid is *also* tuned (the two-stage recipe) it isn't.
        cts_norm = [c.lower().replace('-', ' ').replace('_', ' ') for c in _ct_map]
        if any('end' in c for c in cts_norm) and not any('mid' in c for c in cts_norm):
            require('mid-cell' in config, 'end-cell optimisation requires mid-cell dimensions via "mid-cell" key.')
            require(len(config['mid-cell']) >= 7, 'Incomplete mid cell dimension.')
            self.mid_cell = config['mid-cell']

        self.tune_freq = self.tune_config['freqs']

        self.wakefield_config = {}
        if (any(['ZL' in obj for obj in self.objective_vars])
                or any(['ZT' in obj for obj in self.objective_vars])
                or any([obj in ['k_FM [V/pC]', '|k_loss| [V/pC]', '|k_kick| [V/pC/m]', 'P_HOM [kW]'] for obj in
                        self.objective_vars])):
            require('wakefield_config' in config,
                    'Wakefield impedance objective detected in objectives. Please include a field for wakefield_config.')
            self.wakefield_config = config['wakefield_config']

            if 'uq_config' in self.wakefield_config:
                self.uq_config = self.wakefield_config['uq_config']
                self.wakefield_config['uq_config']['objectives'] = self.objectives
                self.wakefield_config['uq_config']['objectives_unprocessed'] = self.objectives_unprocessed

                if self.uq_config['delta']:
                    require(len(self.uq_config['delta']) == len(self.uq_config['variables']),
                            'The number of deltas must be equal to the number of variables.')

        # eigenmode_config can be at top level or nested inside tune_config
        if 'eigenmode_config' in config:
            self.eigenmode_config = config['eigenmode_config']
        elif 'eigenmode_config' in self.tune_config:
            self.eigenmode_config = self.tune_config['eigenmode_config']

        if self.eigenmode_config and 'uq_config' in self.eigenmode_config:
            self.uq_config = self.eigenmode_config['uq_config']
            if self.uq_config['delta']:
                require(len(self.uq_config['delta']) == len(self.uq_config['variables']),
                        'The number of deltas must be equal to the number of variables.')

        self.df = None

        self.df_global = pd.DataFrame()
        self.objs_dict = {}
        self.constraints_dict = {}
        self.hv_history = []
        self.hv_ref = None
        bar = tqdm(total=self.ng_max)
        # Degenerate-geometry errors AND tune-accuracy failures are expected
        # noise during the EA: random mutation/crossover/chaos generate
        # candidates that cannot tune to the target frequency, and those are
        # simply discarded (they never enter the ranked population). Silence
        # them for the whole loop so the progress bar stays readable — a real
        # failure surfaces as an empty generation ("none survived", not in this
        # list), not a wall of red text.
        with suppress_errors('Parameter set leads to degenerate geometry',
                             'could not be reached',
                             'Tune aborted',
                             'Tune did not reach target',
                             'Tune stage produced no result',
                             'Tuning failed for',
                             'Done Tuning Cavity'):   # the error() 'Failed' report
            self._run_ea(bar)

    def _load_resume_state(self):
        """Locate the last completed generation and reload its state.

        Returns a dict with ``df_global``, ``hv_history``, ``pareto_history``
        and ``last_n`` — or ``None`` if nothing resumable was found.
        """
        if self.opt_solver is None:
            return None
        folder = self.opt_solver.folder
        gens_dir = folder / 'generations'
        if not gens_dir.exists():
            return None

        candidates = []
        for p in gens_dir.glob('g*.xlsx'):
            stem = p.stem[1:]
            if stem.isdigit():
                candidates.append((int(stem), p))
        if not candidates:
            return None
        candidates.sort(key=lambda kv: kv[0])
        last_n, last_path = candidates[-1]

        try:
            df_global = pd.read_excel(last_path)
        except Exception as e:
            error(f'Could not read {last_path} for resume: {e}')
            return None

        # Convergence state (hv/eps histories + the fixed normalisation and last front the
        # eps-progress criterion needs) for a fully stateful resume; fall back to the
        # end-of-run hv_history.json for runs saved before this was persisted per-gen.
        hv_history, eps_history = [], []
        obj_norm = prev_front_norm = None
        cs_path = folder / 'convergence_state.json'
        if cs_path.exists():
            try:
                with open(cs_path) as f:
                    cs = json.load(f)
                hv_history = cs.get('hv_history') or []
                eps_history = [np.inf if e is None else e for e in (cs.get('eps_history') or [])]
                obj_norm = cs.get('obj_norm')
                prev_front_norm = cs.get('prev_front_norm')
            except Exception as e:
                warning(f"Resume: could not read {cs_path} ({e!r}); the convergence "
                        f"history restarts from this generation.")
        if not hv_history:
            hv_path = folder / 'hv_history.json'
            if hv_path.exists():
                try:
                    with open(hv_path) as f:
                        hv_history = json.load(f).get('hv_history', [])
                except Exception:
                    hv_history = []
        # Truncate histories to the completed generations only.
        hv_history = hv_history[:last_n + 1]
        eps_history = eps_history[:last_n + 1]

        pareto_history = []
        ph_path = folder / 'pareto_history.csv'
        if ph_path.exists():
            try:
                ph_df = pd.read_csv(ph_path)
                if 'generation' in ph_df.columns:
                    for g, grp in ph_df.groupby('generation'):
                        if int(g) <= last_n:
                            pareto_history.append(grp.reset_index(drop=True))
            except Exception as e:
                warning(f"Resume: could not read {ph_path} ({e!r}); the Pareto history "
                        f"restarts from this generation.")

        return {
            'df_global': df_global,
            'hv_history': hv_history,
            'eps_history': eps_history,
            'obj_norm': obj_norm,
            'prev_front_norm': prev_front_norm,
            'pareto_history': pareto_history,
            'last_n': last_n,
        }

    def _run_ea(self, bar):
        """Main evolutionary algorithm loop (iterative, not recursive)."""
        # Use optimisation solver's candidates folder if available
        if self.opt_solver is not None:
            folder = self.opt_solver.candidates_folder
        else:
            folder = Path(self.cav.self_dir) / 'optimisation'

        resume_state = self._load_resume_state() if self.resume else None
        start_n = 0

        if resume_state is not None:
            self.df_global = resume_state['df_global']
            self.hv_history = resume_state['hv_history']
            self.eps_history = resume_state['eps_history']
            on = resume_state.get('obj_norm')
            self._obj_norm = (np.array(on[0]), np.array(on[1])) if on else None
            pf = resume_state.get('prev_front_norm')
            self._prev_front_norm = np.array(pf) if pf else None
            self.pareto_history = resume_state['pareto_history']
            start_n = resume_state['last_n'] + 1

            # Re-seed so the offspring we're about to compute match what a
            # fresh run at this generation would have produced — then the
            # per-candidate tune/eigenmode resume can pick up any simulation
            # results left behind by the interrupted run.
            if self.base_seed is not None:
                np.random.seed(int(self.base_seed) + start_n)
                random.seed(int(self.base_seed) + start_n)

            df_prev = self.df_global
            df_cross = (self.crossover(df_prev, start_n, self.crossover_factor)
                        if len(df_prev) > 1 else pd.DataFrame())
            df_mutation = self.mutation(df_prev, start_n, self.mutation_factor)
            df_chaos = self.chaos(self.chaos_factor, start_n)
            self.df = pd.concat([df_cross, df_mutation, df_chaos])

            folder.mkdir(parents=True, exist_ok=True)
            bar.update(start_n)
            info(f'Resuming optimisation from generation {start_n} '
                 f'({len(self.df_global)} rows carried over from g{start_n - 1}.xlsx).')
        else:
            self.df = self.generate_initial_population(self.initial_points, 0)
            if folder.exists():
                for filepath in folder.iterdir():
                    try:
                        if filepath.is_dir():
                            shutil.rmtree(filepath)
                        else:
                            filepath.unlink()
                    except Exception as e:
                        error(f"Could not remove {filepath}: {e}")
            else:
                folder.mkdir(parents=True, exist_ok=True)

        converged = False
        for n in range(start_n, self.ng_max):
            df = self._evaluate_generation(n)
            if df is None:
                return

            # Convergence: eps-progress (additive eps-indicator between successive fronts)
            # below tolerance for eps_consecutive generations. Reference-free and
            # monotonically decaying to 0 as the front stabilises -- unlike the
            # moving-reference hypervolume, which could never drop below its tolerance.
            k = self.eps_consecutive
            if len(self.eps_history) >= k:
                recent = np.array(self.eps_history[-k:])
                if np.all(np.isfinite(recent)) and np.all(recent < self.eps_tol):
                    info(f"Converged at generation {n}: eps-progress < {self.eps_tol} for "
                         f"{k} consecutive generations (Pareto front no longer improving).")
                    converged = True
                    bar.update(self.ng_max - n)
                    break

            # Birth next generation from current population
            # Use n+1 so offspring keys match the generation they'll be evaluated in
            if self.base_seed is not None:
                np.random.seed(int(self.base_seed) + n + 1)
                random.seed(int(self.base_seed) + n + 1)
            df_cross = self.crossover(df, n + 1, self.crossover_factor) if len(df) > 1 else pd.DataFrame()
            df_mutation = self.mutation(df, n + 1, self.mutation_factor)
            df_chaos = self.chaos(self.chaos_factor, n + 1)

            self.df = pd.concat([df_cross, df_mutation, df_chaos])

            bar.update(1)
            info("=" * 80)

        if not converged:
            info(f"Reached maximum generations ({self.ng_max}) without convergence.")

        # Close the bar here: left open, its last refresh landed in whatever printed
        # next (in a notebook, under the following cell's output).
        bar.close()
        end = datetime.datetime.now()
        info("End time: ", end)

        # Save HV history for later retrieval via plot_convergence()
        if self.opt_solver is not None and len(self.hv_history) > 0:
            try:
                hv_path = self.opt_solver.folder / 'hv_history.json'
                with open(hv_path, 'w') as f:
                    json.dump({'hv_history': self.hv_history, 'hv_tol': self.hv_tol}, f)
            except Exception as e:
                warning(f"Could not save the hypervolume history ({e!r}); "
                        f"plot_convergence() will have nothing to show.")
        # The run used to draw this history itself; like every other analysis it
        # now leaves plotting to the caller: study.optimisation.plot_convergence().

    def _evaluate_generation(self, n):
        """Evaluate a single generation: simulate, collect results, rank, select. Returns df or None."""
        df = self.df

        # Remove duplicates already in global dataframe
        compared_cols = list(self.bounds.keys())
        if not self.df_global.empty:
            df_temp = df.set_index(compared_cols)
            df_global_temp = self.df_global.set_index(compared_cols)
            mask = ~df_temp.index.isin(df_global_temp.index)
            df = df.iloc[mask]

        # Spawn candidates into flat folder
        if self.opt_solver is not None:
            spawn_folder = str(self.opt_solver.candidates_folder)
        else:
            spawn_folder = str(Path(self.cav.self_dir) / 'optimisation')

        # Map each bounds name to *this model's* parameter key(s), via the same
        # resolver the tuner uses: A -> A_m (elliptical mid-cell), A -> A_el
        # (end cell), Ri -> Ri (pillbox), R6 -> R6 (gun). So optimisation is
        # driven by the model's own tune variables, not a hardcoded A..Req list.
        # The end-cell alias fans a single variable out to BOTH ends, tied:
        # A_e -> A_el AND A_er (same value), keeping the cavity symmetric.
        df_spawn = df.copy()
        for v in self.bounds.keys():
            if v not in df_spawn.columns:
                continue
            targets = _resolve_opt_columns(v, self.cell_type, self.cav)
            for t in targets:
                df_spawn[t] = df[v]
            if v not in targets:                  # consumed alias / renamed column
                df_spawn.drop(columns=[v], inplace=True)
        cavs_object = self.cav.spawn(df_spawn, spawn_folder)
        cavs_dict = cavs_object.cavities_dict

        # Run tuning (which internally runs eigenmode). A 2-cell tune returns a
        # FAMILY, fanned out here into one pre-tuned pseudo-candidate per member;
        # each becomes its own objective row. Members of a candidate share the shape
        # (bounds) variables, so a ``_family_split`` column keeps them distinct through
        # the duplicate-drop and ranking below (full fan-out: N rows per candidate).
        eval_cavs, parent_map = self.run_tune_opt(cavs_dict, self.tune_config)
        if parent_map and set(parent_map) != set(cavs_dict):
            fam_rows = []
            for mkey, pkey in parent_map.items():
                row = df.loc[pkey].copy()
                row.name = mkey
                row['_family_split'] = int(mkey.split('::m')[1]) if '::m' in str(mkey) else 0
                fam_rows.append(row)
            df = pd.DataFrame(fam_rows)
            # Rebuilding from Series keeps the keys but drops the index NAME;
            # 'key' is the frame's invariant identity here, so restore it.
            df.index.name = 'key'
        cavs_dict = eval_cavs

        # Get successfully tuned geometries. Post-refactor, tune artefacts
        # live at <self_dir>/tuned/tune_info/tune_res.json keyed by cell
        # type. Fall back to the legacy location for older on-disk runs.

        processed_keys = []
        tune_result = []
        for key, scav in cavs_dict.items():
            new_path = Path(scav.self_dir) / 'tuned' / 'tune_info' / 'tune_res.json'
            legacy_path = Path(scav.self_dir) / 'eigenmode' / 'tune_res.json'
            filename = new_path if new_path.exists() else legacy_path
            try:
                with open(filename, 'r') as file:
                    tune_res = json.load(file)

                last = last_stage_result(tune_res) or {}
                freq = last.get('FREQ')
                tuned_vars = last.get('TUNED VARIABLES') or (
                    [last['TUNED VARIABLE']] if 'TUNED VARIABLE' in last else [])
                if not tuned_vars or freq is None:
                    info(f'Incomplete tune result for {scav.self_dir}, skipping.')
                    continue
                # Read the tuned value through the model's own accessor, not by
                # indexing last['parameters'] directly: a spline's 'p3_r' is a
                # control-point coordinate (parameters stores 'p3' = [z, r]), so
                # a flat lookup KeyErrors. get_tune_value knows each model's
                # representation (elliptical 'Req_m', gun 'R6', spline 'p3_r').
                tuned_cav = scav.tuned
                if tuned_cav is not None:
                    tune_variable_value = tuned_cav.get_tune_value(tuned_vars[-1])
                else:
                    tune_variable_value = last['parameters'].get(tuned_vars[-1])

                tune_result.append([tune_variable_value, freq])
                processed_keys.append(key)
            except FileNotFoundError:
                info(f'Results not found for {scav.self_dir}, tuning probably failed.')

        df = df.loc[processed_keys]
        df.loc[:, [self.tune_parameter, 'freq [MHz]']] = tune_result

        # Eigenmode objective variables. These are polarisation-qualified
        # ('monopole:R/Q [Ohm]', 'dipole:2:freq [MHz]'); the wakefield objectives
        # (ZL/ZT) carry no polarisation and are handled further down.
        eig_objectives = [v for v in self.objective_vars if isinstance(v, str) and SEP in v]

        if eig_objectives:
            obj_result = []
            processed_keys = []
            tuned_keys = set(df.index)
            for key, scav in cavs_dict.items():
                if key not in tuned_keys:
                    continue
                # Post-refactor, eigenmode ran on the *tuned* cavity, so its results
                # live at <self_dir>/tuned/eigenmode/<pol>/. Fall back to the untuned
                # cavity's path for older runs.
                tuned_cav = scav.tuned
                candidates = [tuned_cav.eigenmode_dir] if tuned_cav is not None else []
                candidates.append(scav.eigenmode_dir)
                for eig_dir in candidates:
                    try:
                        values = read_objective_values(eig_dir, eig_objectives)
                    except (ValueError, OSError):
                        continue
                    # Order by the objective list, not by qois.json key order —
                    # otherwise the values silently misalign with their names.
                    obj_result.append([values[parse_objective(o).column] for o in eig_objectives])
                    processed_keys.append(key)
                    break

            if len(processed_keys) == 0:
                error("Unfortunately, none survived: no candidate produced the objectives.\n"
                      "Every candidate either had a degenerate geometry or failed to tune "
                      "or to solve.\n"
                      "Check the variable bounds or increase the number of initial geometries.\n"
                      "Tune ended.")
                return None

            df = df.loc[processed_keys]

            # Columns are the objectives themselves, in order — obj_result rows were
            # built in the same order, so names and values cannot drift apart.
            df[eig_objectives] = obj_result

        # Wakefield objective variables
        for o in self.objectives:
            if "ZL" in o[1] or "ZT" in o[1] or o[1] in ['k_FM [V/pC]', '|k_loss| [V/pC]', '|k_kick| [V/pC/m]',
                                                        'P_HOM [kW]']:
                wake_shape_space = self.run_wakefield_opt(df, self.wakefield_config, cavs_dict)

                df_wake, processed_keys = get_wakefield_objectives_value(wake_shape_space,
                                                                         self.objectives_unprocessed,
                                                                         Path(cavs_object.projectDir),
                                                                         key_subdir='tuned')
                # 'key' is df's INDEX here (set at line ~696) but a COLUMN in
                # df_wake, so a plain merge(on='key') raises KeyError. Lift the
                # index to a column for the merge, then restore it: everything
                # downstream (the UQ join, df.index iteration) keys off the index.
                # reset_index(names=...) rather than reset_index() because the
                # family fan-out above rebuilds df from Series and drops the name.
                df = (df.reset_index(names='key')
                        .merge(df_wake, on='key', how='inner')
                        .set_index('key'))
                break

        # Apply UQ
        if self.uq_config:
            uq_result_dict = {}
            # Objectives are polarisation-qualified ('monopole:Epk/Eacc []');
            # EIGENMODE_QOIS holds the bare names, so compare on the suffix.
            def _bare(name):
                return name.split(':')[-1].strip()
            # 'key' is the dataframe INDEX throughout _evaluate_generation (as in
            # the non-UQ path), not a column — iterate/join on the index.
            for key in df.index:
                # Locate this candidate's uq.json files via the cavity object
                # (robust to the project-vs-candidates-folder layout, like the
                # eigenmode objectives above). The eigenmode UQ is in <cav>/uq/, the
                # wakefield UQ in <cav>/wakefield/uq/: they used to share one
                # uq.json, so a run with both kinds of objective lost one of them.
                scav = cavs_dict.get(key)
                if scav is None:
                    continue
                tuned = scav.tuned
                roots = ([Path(tuned.self_dir)] if tuned is not None else []) + [Path(scav.self_dir)]

                def _first(*parts):
                    found = (r.joinpath(*parts) for r in roots)
                    return next((f for f in found if f.exists()), None)

                filename_eigen = _first('uq', 'uq.json')
                filename_abci = _first('wakefield', 'uq', 'uq.json') or filename_eigen
                if filename_eigen is None and filename_abci is None:
                    continue
                if filename_eigen is not None:
                    uq_result_dict[key] = []
                    with open(filename_eigen, "r") as infile:
                        uq_d = json.load(infile)
                        for o in self.objectives:
                            if _bare(o[1]) in EIGENMODE_QOIS:
                                expe = uq_d[o[1]]['expe'][0]
                                std = uq_d[o[1]]['stdDev'][0]
                                uq_result_dict[key].append(expe)
                                uq_result_dict[key].append(std)
                                uq_result_dict[key].append(_uq_robust_value(o, expe, std))

                if filename_abci is not None:
                    if key not in uq_result_dict:
                        uq_result_dict[key] = []
                    with open(filename_abci, "r") as infile:
                        uq_d = json.load(infile)
                        for o in self.objectives:
                            if _bare(o[1]) not in EIGENMODE_QOIS:
                                expe = uq_d[o[1]]['expe'][0]
                                std = uq_d[o[1]]['stdDev'][0]
                                uq_result_dict[key].append(expe)
                                uq_result_dict[key].append(std)
                                uq_result_dict[key].append(_uq_robust_value(o, expe, std))

            uq_column_names = []
            for o in self.objectives:
                uq_column_names.append(fr'E[{o[1]}]')
                uq_column_names.append(fr'std[{o[1]}]')
                uq_column_names.append(_uq_col_name(o))

            df_uq = pd.DataFrame.from_dict(uq_result_dict, orient='index')

            require(len(df_uq) > 0, 'Unfortunately, no geometry was returned from uq, optimisation terminated.')
            df_uq.columns = uq_column_names
            # df_uq is keyed by the same candidate key as df's index -> join on it.
            df = df.join(df_uq, how='inner')

        # Filter by constraints
        for col, op_func, val in self.constraints:
            df = df.loc[op_func(df[col], val)]

        # Record each candidate's generation as a column: the ranking below resets
        # the index, which dropped the key that encoded it, so the saved history had
        # no generation and plot_history(color_by_gen=True) drew one colour.
        df['generation'] = n

        # Merge with global (elite archive) dataframe
        if not self.df_global.empty:
            df = pd.concat([self.df_global, df], ignore_index=True)
            # Drop exact duplicates that may arise from elitism. Family members of the
            # same candidate share the bounds variables, so keep ``_family_split`` in
            # the identity (when fanned out) or they would collapse to one design.
            dedup_subset = list(self.bounds.keys())
            if '_family_split' in df.columns:
                dedup_subset = dedup_subset + ['_family_split']
            df = df.drop_duplicates(subset=dedup_subset, keep='first').reset_index(drop=True)

        # Rank shapes by objectives
        df['total_rank'] = 0.0

        for i, obj in enumerate(self.objectives):
            if self.uq_config:
                col = _uq_col_name(obj)
                ascending = (obj[0] != 'max')
                df[f'rank_{col}'] = df[col].rank(ascending=ascending) * self.weights[i]
                df['total_rank'] = df['total_rank'] + df[f'rank_{col}']
            else:
                if obj[0] == "min":
                    df[f'rank_{obj[1]}'] = df[obj[1]].rank() * self.weights[i]
                elif obj[0] == "max":
                    df[f'rank_{obj[1]}'] = df[obj[1]].rank(ascending=False) * self.weights[i]
                elif obj[0] == "equal" and obj[1] != 'freq [MHz]':
                    df[f'rank_{obj[1]}'] = (df[obj[1]] - obj[2]).abs().rank() * self.weights[i]

                df['total_rank'] = df['total_rank'] + df[f'rank_{obj[1]}']

        # Normalize and sort
        tot = df.pop('total_rank')
        df['total_rank'] = tot / sum(self.weights)

        df = df.sort_values(by=['total_rank']).reset_index(drop=True)

        # Pareto front (sets self.poc; reorder puts the non-dominated rows first)
        reorder_indx, pareto_indx_list = self.pareto_front(df)
        df = df.loc[reorder_indx, :].dropna().reset_index(drop=True)

        # Objectives as a minimised array for the surviving set and its Pareto front,
        # normalised on a scale fixed at the FIRST front so hypervolume and eps stay
        # comparable across generations.
        min_all = self._min_transform(df)
        front_min = min_all[self._nondominated_mask(min_all)]
        if len(front_min) > 0:
            front_norm = self._normalise(front_min, set_scale=(self._obj_norm is None))

            # Hypervolume: a LOGGED quality metric only, against a reference fixed ONCE
            # (never expanded, so HV stays comparable). Points beyond it contribute nothing.
            if self.hv_ref is None:
                self.hv_ref = np.full(front_norm.shape[1], 1.1)
            self.hv_history.append(compute_hypervolume(front_norm, self.hv_ref))

            # eps-progress: the CONVERGENCE signal -- how far the previous front must shift
            # to cover the current one (additive eps-indicator, normalised). Decays to 0.
            self.eps_history.append(self._additive_epsilon(self._prev_front_norm, front_norm))
            self._prev_front_norm = front_norm

        # Bounded elite archive: NSGA-II environmental selection to <= archive_size.
        # Keeps the non-dominated front (F1) first, so the first self.poc rows stay the
        # Pareto front for saving/plotting.
        df, min_all = self._truncate_archive(df, min_all)
        self.df_global = df
        self.poc = int(self._nondominated_mask(min_all).sum())

        if self.df_global.shape[0] == 0:
            error("Unfortunately, none survived the constraints and the program has to end.")
            return None
        done(self.df_global)

        # Save dataframe
        if self.opt_solver is not None:
            save_folder = self.opt_solver.folder
        else:
            save_folder = Path(self.cav.self_dir) / 'optimisation'
        generations_folder = save_folder / 'generations'
        generations_folder.mkdir(parents=True, exist_ok=True)
        filename = generations_folder / f'g{n}.xlsx'
        self.recursive_save(self.df_global, filename, reorder_indx)

        # Save pareto front and history for the solver
        # After reorder + reset_index, Pareto-optimal rows are the first self.poc rows
        pareto_df = self.df_global.iloc[:self.poc].copy()
        pareto_df['generation'] = n
        self.pareto_history.append(pareto_df)

        if self.opt_solver is not None:
            try:
                self.df_global.to_csv(save_folder / 'history.csv', index=False)
                pareto_df.to_csv(save_folder / 'pareto_front.csv', index=False)

                # Save full pareto history (all generations)
                pareto_hist_df = pd.concat(self.pareto_history, ignore_index=True)
                pareto_hist_df.to_csv(save_folder / 'pareto_history.csv', index=False)

                # Save objective metadata so plots know which columns to use
                obj_meta = {
                    'objectives': self.objectives,
                    'objective_vars': self.objective_vars,
                    'uq_config': bool(self.uq_config),
                }
                with open(save_folder / 'objective_meta.json', 'w') as f:
                    json.dump(obj_meta, f, indent=2)

                # Persist convergence state EVERY generation so an interrupted run can
                # resume fully stateful (hv/eps histories + the fixed normalisation and
                # last front the eps-progress criterion needs). inf (first eps) -> None.
                conv_state = {
                    'hv_history': self.hv_history,
                    'eps_history': [None if not np.isfinite(e) else e for e in self.eps_history],
                    'obj_norm': ([self._obj_norm[0].tolist(), self._obj_norm[1].tolist()]
                                 if self._obj_norm is not None else None),
                    'prev_front_norm': (self._prev_front_norm.tolist()
                                        if self._prev_front_norm is not None else None),
                }
                with open(save_folder / 'convergence_state.json', 'w') as f:
                    json.dump(conv_state, f)
            except Exception as e:
                warning(f"Could not save the convergence state ({e!r}); a resumed run "
                        f"will restart its convergence history.")

        return df

    def run_tune_opt(self, cav_dict, tune_config):
        processes = tune_config.get('processes', 1)
        if processes <= 0:
            error('Number of processes must be greater than zero.')
            processes = 1

        # Integrity-based skip: any candidate whose tuned results already
        # exist on disk (from a prior interrupted run) is dropped from the
        # tune batch. Its .tuned folder will still be picked up below for
        # eigenmode + downstream objective collection.
        to_tune = cav_dict
        if self.resume:
            to_tune = {k: c for k, c in cav_dict.items()
                       if not self._candidate_tune_complete(c)}
            if len(to_tune) < len(cav_dict):
                info(f'Resume: skipping tune on '
                     f'{len(cav_dict) - len(to_tune)} / {len(cav_dict)} '
                     f'candidate(s) with existing tune_res.json.')

        if to_tune:
            run_tune_parallel(to_tune, tune_config)

        # Build the evaluation set. A 2-cell tune leaves a *family* (family.json);
        # fan it out into one pre-tuned pseudo-candidate per member -- each with its
        # own workspace and tuned/ folder -- so the existing objective collection
        # evaluates every member (full fan-out: N objective rows per candidate).
        # A single-design tune (equal_cell_freq=True or non-2-cell) yields one entry.
        # Returns ``(eval_cavs, parent_map)``: eval_cavs is keyed by the (possibly
        # fanned) evaluation key, parent_map maps each back to its spawn candidate.
        eval_cavs = {}
        parent_map = {}
        for key, cav in cav_dict.items():
            cav._tuned_cavity = None  # force lazy reload from disk
            fam_path = Path(cav.self_dir) / 'tuned' / 'tune_info' / 'family.json'
            if fam_path.exists():
                with open(fam_path) as f:
                    manifest = json.load(f)
                for i, (mcav, meta) in enumerate(zip(cav.tune.family, manifest['members'])):
                    mkey = f'{key}::m{i}'
                    mdir = Path(cav.self_dir) / 'family' / f'm{i}'
                    mcav.set_workspace(str(mdir))
                    tinfo = mdir / 'tuned' / 'tune_info'
                    tinfo.mkdir(parents=True, exist_ok=True)
                    with open(tinfo / 'tune_res.json', 'w') as f:
                        json.dump({'family': {'parameters': meta['parameters'],
                                              'TUNED VARIABLES': ['Req_m', 'L_el'],
                                              'FREQ': meta['FREQ']}}, f, indent=4, default=str)
                    with open(tinfo / 'tuned_parameters.json', 'w') as f:
                        json.dump(meta['parameters'], f, indent=4, default=str)
                    with open(tinfo / 'tune_status.json', 'w') as f:
                        json.dump({'status': 'converged', 'reason': 'family member',
                                   'target_freq': manifest['target_freq']}, f, indent=4, default=str)
                    mcav._tuned_cavity = None
                    if mcav.tuned is not None:
                        eval_cavs[mkey] = mcav
                        parent_map[mkey] = key
            elif cav.tuned is not None:
                eval_cavs[key] = cav
                parent_map[key] = key

        # Eigenmode objectives need an eigenmode solve of every candidate, with the
        # default settings when no eigenmode_config is given. (Without one, the
        # candidates used to be left unsolved, and the run ended in "none
        # survived" with a message blaming degenerate geometries.)
        eig_objectives = [v for v in self.objective_vars if isinstance(v, str) and SEP in v]
        if eval_cavs and (self.eigenmode_config or eig_objectives):
            eig_cfg = dict(self.eigenmode_config or {})
            # Solve every polarisation an objective names, as a UQ run does: the
            # candidates were solved for the configured polarisation alone (the
            # monopole by default), so a 'dipole:...' objective found nothing and
            # every candidate was dropped.
            eig_cfg['polarisation'] = sorted(
                set(parse_polarisations(eig_cfg.get('polarisation', 0)))
                | set(objective_polarisations(eig_objectives)))
            eig_cfg['target'] = run_eigenmode_s
            # On resume, let eigenmode reuse any pre-existing qois.json.
            if self.resume:
                eig_cfg.setdefault('rerun', False)
            tuned_cavs_dict = {k: c.tuned for k, c in eval_cavs.items() if c.tuned is not None}
            run_eigenmode_parallel(tuned_cavs_dict, eig_cfg, self.projectDir)
        return eval_cavs, parent_map

    @staticmethod
    def _candidate_tune_complete(cav):
        """Integrity check: does this candidate already have a valid tune_res.json?"""
        try:
            tune_res = Path(cav.self_dir) / 'tuned' / 'tune_info' / 'tune_res.json'
            if not tune_res.exists() or tune_res.stat().st_size == 0:
                return False
            with open(tune_res, 'r') as f:
                data = json.load(f)
            return bool(data)
        except Exception:
            return False

    def run_wakefield_opt(self, df, wakefield_config, cavs_dict):
        """Run wakefield analysis on the tuned cavities.

        Returns a shape_space dict keyed by candidate name so
        ``get_wakefield_objectives_value`` can iterate it and locate the
        ABCI output under ``<projectDir>/<key>/tuned/wakefield/``.
        """
        # The defaults go in underneath, at the top level where the deck writer
        # reads them unless a nested beam_config / wake_config / mesh_config says
        # otherwise. This used to nest hard-coded copies there, so every candidate
        # ran with a 25 mm bunch and a 50 m wake whatever the config asked for.
        wakefield_config = merge_config(DEFAULT_WAKEFIELD_CONFIG, wakefield_config)

        processes = wakefield_config.get('processes', 1)
        if processes <= 0:
            error('Number of processes must be greater than zero.')
            processes = 1
        wakefield_config['processes'] = processes

        # Only run wakefield on candidates that survived tuning.
        survived_keys = df['key'].tolist() if 'key' in df.columns else list(df.index)
        tuned_cavs_dict = {}
        for key in survived_keys:
            cav = cavs_dict.get(key)
            if cav is None:
                continue
            tuned = cav.tuned
            if tuned is not None:
                tuned_cavs_dict[key] = tuned

        if tuned_cavs_dict:
            wk_cfg = dict(wakefield_config)
            wk_cfg['target'] = run_wakefield_s
            run_wakefield_parallel(tuned_cavs_dict, wk_cfg)

        # Build a shape_space dict for `get_wakefield_objectives_value`
        # (it only iterates keys — the values are unused).
        return {key: None for key in tuned_cavs_dict}

    def generate_initial_population(self, initial_points, n):
        method_name = list(self.method.keys())[0]

        if method_name == "LHS":
            seed = self.method['LHS'].get('seed') or None

            columns = list(self.bounds.keys())
            dim = len(columns)
            l_bounds = np.array(list(self.bounds.values()))[:, 0]
            u_bounds = np.array(list(self.bounds.values()))[:, 1]

            const_var = []
            for i in range(dim - 1, -1, -1):
                if l_bounds[i] == u_bounds[i]:
                    const_var.append([columns[i], l_bounds[i]])
                    del columns[i]
                    l_bounds = np.delete(l_bounds, i)
                    u_bounds = np.delete(u_bounds, i)

            reduced_dim = len(columns)
            sampler = qmc.LatinHypercube(d=reduced_dim, scramble=False, seed=seed)
            _ = sampler.reset()
            sample = sampler.random(n=initial_points)
            self.discrepancy = qmc.discrepancy(sample)

            sample = qmc.scale(sample, l_bounds, u_bounds)

            df = pd.DataFrame()
            df['key'] = [f"G{n}_C{i}_P" for i in range(initial_points)]
            df[columns] = sample

            for i in range(len(const_var) - 1, -1, -1):
                df[const_var[i][0]] = np.ones(initial_points) * const_var[i][1]

            return df.set_index('key')

        elif method_name == "Sobol Sequence":
            seed = self.method['Sobol Sequence'].get('seed') or None

            columns = list(self.bounds.keys())
            dim = len(columns)
            index = self.method["Sobol Sequence"]['index']
            l_bounds = np.array(list(self.bounds.values()))[:, 0]
            u_bounds = np.array(list(self.bounds.values()))[:, 1]

            const_var = []
            for i in range(dim - 1, -1, -1):
                if l_bounds[i] == u_bounds[i]:
                    const_var.append([columns[i], l_bounds[i]])
                    del columns[i]
                    l_bounds = np.delete(l_bounds, i)
                    u_bounds = np.delete(u_bounds, i)

            reduced_dim = len(columns)
            sampler = qmc.Sobol(d=reduced_dim, scramble=False, seed=seed)
            _ = sampler.reset()
            sample = sampler.random_base2(m=index)
            sample = qmc.scale(sample, l_bounds, u_bounds)

            df = pd.DataFrame()
            df['key'] = [f"G0_C{i}_P" for i in range(initial_points)]
            df[columns] = sample

            for i in range(len(const_var) - 1, -1, -1):
                df[const_var[i][0]] = np.ones(initial_points) * const_var[i][1]

            return df.set_index('key')

        elif method_name == "Random":
            data = {'key': [f"G{n}_C{i}_P" for i in range(initial_points)]}
            for var, bounds in self.bounds.items():
                data[var] = random.sample(
                    list(np.linspace(bounds[0], bounds[1], initial_points * 2)),
                    initial_points)
            return pd.DataFrame.from_dict(data).set_index('key')

        elif method_name == "Uniform":
            data = {'key': [f"G{n}_C{i}_P" for i in range(initial_points)]}
            for var, bounds in self.bounds.items():
                data[var] = np.linspace(bounds[0], bounds[1], initial_points)
            return pd.DataFrame.from_dict(data).set_index('key')

    @staticmethod
    def process_constraints(constraints):
        """Parse constraint dict into (column, operator_func, value) tuples."""
        processed = []
        for key, bounds in constraints.items():
            if isinstance(bounds, list):
                if len(bounds) == 2:
                    processed.append((key, operator.gt, bounds[0]))
                    processed.append((key, operator.lt, bounds[1]))
                else:
                    processed.append((key, operator.gt, bounds[0]))
            else:
                processed.append((key, operator.eq, bounds))
        return processed

    def crossover(self, df, generation, n_offspring):
        """Simulated Binary Crossover (SBX) between tournament-selected parents."""
        vars_list = list(self.bounds.keys())
        l_bounds = np.array([self.bounds[v][0] for v in vars_list])
        u_bounds = np.array([self.bounds[v][1] for v in vars_list])
        eta = self.eta_sbx
        pool_size = min(self.elites_to_crossover, len(df))

        rows = []
        for i in range(int(n_offspring)):
            # Tournament selection: pick 2 distinct parents from top-ranked pool
            idx = np.random.choice(pool_size, size=2, replace=False)
            p1 = df.iloc[idx[0]][vars_list].values.astype(float)
            p2 = df.iloc[idx[1]][vars_list].values.astype(float)

            # SBX operator (per variable)
            child = np.empty_like(p1)
            for j in range(len(vars_list)):
                if l_bounds[j] == u_bounds[j]:
                    child[j] = p1[j]
                    continue

                u = np.random.random()
                if u <= 0.5:
                    beta = (2.0 * u) ** (1.0 / (eta + 1.0))
                else:
                    beta = (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0))

                child[j] = 0.5 * ((1 + beta) * p1[j] + (1 - beta) * p2[j])

            # Clip to bounds
            child = np.clip(child, l_bounds, u_bounds)
            rows.append(child)

        df_co = pd.DataFrame(rows, columns=vars_list)
        df_co.index = [f"G{generation}_C{i}_CO" for i in range(n_offspring)]
        df_co.index.name = 'key'
        return df_co

    def mutation(self, df, n, n_mutants):
        """Gaussian mutation: perturb top individuals with per-variable Gaussian noise, clipped to bounds."""
        vars_list = list(self.bounds.keys())
        l_bounds = np.array([self.bounds[v][0] for v in vars_list])
        u_bounds = np.array([self.bounds[v][1] for v in vars_list])
        ranges = u_bounds - l_bounds
        sigma = self.mutation_sigma

        n_parents = int(min(n_mutants, len(df)))

        rows = []
        for i in range(n_parents):
            parent = df.iloc[i][vars_list].values.astype(float)
            noise = np.random.normal(0, sigma, size=len(vars_list)) * ranges
            # Don't mutate fixed variables
            noise[ranges == 0] = 0.0
            child = np.clip(parent + noise, l_bounds, u_bounds)
            rows.append(child)

        df_mut = pd.DataFrame(rows, columns=vars_list)
        df_mut.index = [f"G{n}_C{i}_M" for i in range(n_parents)]
        df_mut.index.name = 'key'
        return df_mut

    def chaos(self, f, n):
        return self.generate_initial_population(f, n)

    @staticmethod
    def remove_duplicate_values(d):
        temp = []
        res = dict()
        for key, val in d.items():
            if val not in temp:
                temp.append(val)
                res[key] = val
        return res

    @staticmethod
    def proof_filename(filepath):
        if filepath.split('.')[-1] != 'json':
            filepath = f'{filepath}.json'
        return filepath

    def recursive_save(self, df, filename, pareto_index):
        styler = self.color_pareto(df, self.poc)
        try:
            styler.to_excel(filename)
        except PermissionError:
            filename = Path(filename)
            filename = filename.with_name(f'{filename.stem}_1.xlsx')
            self.recursive_save(df, filename, pareto_index)

    # ---- bounded-archive + eps-progress helpers (NSGA-II-style selection) ----

    def _min_transform(self, df):
        """Objective columns of *df* as a minimisation array: 'max' negated, 'equal'
        -> |value - target|, 'min' unchanged. One column per objective."""
        cols = ([_uq_col_name(o) for o in self.objectives] if self.uq_config
                else self.objective_vars)
        vals = df.loc[:, cols].to_numpy(dtype=float).copy()
        for i, obj in enumerate(self.objectives):
            if obj[0] == 'max':
                vals[:, i] = -vals[:, i]
            elif obj[0] == 'equal':
                vals[:, i] = np.abs(vals[:, i] - obj[2])
        return vals

    def _normalise(self, min_vals, set_scale=False):
        """Normalise minimised objectives to ~[0, 1] using a range fixed on the first
        front (``set_scale``), so hypervolume and eps are comparable across generations."""
        if set_scale or self._obj_norm is None:
            lo, hi = np.min(min_vals, axis=0), np.max(min_vals, axis=0)
            span = np.where(hi - lo > 1e-30, hi - lo, 1.0)
            self._obj_norm = (lo, span)
        lo, span = self._obj_norm
        return (min_vals - lo) / span

    @staticmethod
    def _nondominated_mask(pts):
        """Boolean mask of the non-dominated rows of *pts* (all objectives minimised)."""
        if len(pts) == 0:
            return np.zeros(0, dtype=bool)
        return np.asarray(paretoset(pts, sense=['min'] * pts.shape[1]), dtype=bool)

    @staticmethod
    def _crowding_distance(pts):
        """NSGA-II crowding distance for a set of (minimised) objective vectors."""
        n = len(pts)
        if n <= 2:
            return np.full(n, np.inf)
        cd = np.zeros(n)
        for j in range(pts.shape[1]):
            order = np.argsort(pts[:, j])
            cd[order[0]] = cd[order[-1]] = np.inf
            span = pts[order[-1], j] - pts[order[0], j]
            if span > 0:
                cd[order[1:-1]] += (pts[order[2:], j] - pts[order[:-2], j]) / span
        return cd

    def _truncate_archive(self, df, min_vals):
        """Environmental selection: keep at most ``archive_size`` rows via non-dominated
        sort + crowding distance (NSGA-II). Returns the truncated (df, min_vals)."""
        if self.archive_size is None or len(df) <= self.archive_size:
            return df, min_vals
        remaining = np.arange(len(df))
        kept = []
        while len(kept) < self.archive_size and len(remaining):
            nd = self._nondominated_mask(min_vals[remaining])
            front = remaining[nd]
            if len(kept) + len(front) <= self.archive_size:
                kept.extend(front.tolist())
                remaining = remaining[~nd]
            else:
                need = self.archive_size - len(kept)
                cd = self._crowding_distance(min_vals[front])
                kept.extend(front[np.argsort(-cd)[:need]].tolist())
                break
        kept = np.array(kept, dtype=int)
        return df.iloc[kept].reset_index(drop=True), min_vals[kept]

    @staticmethod
    def _additive_epsilon(prev, cur):
        """Additive eps-indicator I_eps+(prev, cur): the smallest shift the PREVIOUS front
        must take to weakly dominate the CURRENT one (objectives minimised + normalised).
        > 0 while the front keeps improving; -> 0 at convergence. Reference-free."""
        if prev is None or len(prev) == 0 or len(cur) == 0:
            return np.inf
        return float(max(np.min(np.max(prev - c, axis=1)) for c in cur))

    def pareto_front(self, df):
        if self.uq_config:
            obj = [_uq_col_name(o) for o in self.objectives]
            datapoints = df.loc[:, obj]
        else:
            datapoints = df.loc[:, self.objective_vars]

        sense = []
        for o in self.objectives:
            if o[0] == 'min':
                sense.append('min')
            elif o[0] == "equal":
                sense.append('diff')
            elif o[0] == 'max':
                sense.append('max')

        bool_array = paretoset(datapoints, sense=sense)
        lst = np.where(bool_array)[0]
        self.poc = len(lst)

        reorder_idx = list(lst) + [i for i in range(len(df)) if i not in lst]
        return reorder_idx, lst

    @staticmethod
    def negate_list(ll, arg):
        if arg == 'max':
            return ll
        else:
            return [-x for x in ll]

    @staticmethod
    def overwriteFolder(invar, projectDir):
        path = Path(projectDir) / '_optimisation' / f'_process_{invar}'
        if path.exists():
            shutil.rmtree(path)
            # Flush any internal caches if necessary
        path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def copyFiles(invar, parentDir, projectDir):
        src = Path(parentDir) / 'exe' / 'SLANS_exe'
        dst = Path(projectDir) / '_optimisation' / f'_process_{invar}' / 'SLANS_exe'
        shutil.copytree(src, dst, dirs_exist_ok=True)

    @staticmethod
    def color_pareto(df, no_pareto_optimal):
        def color(row):
            if row.iloc[0] in df.index.tolist()[0:no_pareto_optimal]:
                return ['background-color: #6bbcd1'] * len(row)
            return [''] * len(row)

        styler = df.style
        styler.apply(color, axis=1)
        return styler
