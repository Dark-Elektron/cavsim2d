"""Shape-dictionary manipulation: continuity, perturbation and tabulation."""
import copy
import json
import os
import re
import numpy as np
import pandas as pd
from cavsim2d.utils.data_utils import VAR_NAMES
from cavsim2d.utils.quadrature import generate_nodes


def enforce_Req_continuity(par_mid, par_end_l, par_end_r, cell_type=None):
    """
    Enforce continuity at iris and equator of cavities

    Parameters
    ----------
    par_mid
    par_end_l
    par_end_r
    cell_type

    Returns
    -------

    """

    if cell_type:
        ct = cell_type.lower().replace('-', ' ').replace('_', ' ')
        if ct == 'mid cell':
            par_mid[6] = par_end_r[6]
            par_end_l[6] = par_end_r[6]
        elif ct == 'end cell':
            par_end_l[6] = par_mid[6]
            par_end_r[6] = par_mid[6]
        elif ct == 'single cell':
            par_mid[6] = par_end_r[6]
            par_end_l[6] = par_end_r[6]
        else:
            par_mid[6] = par_end_r[6]
            par_end_l[6] = par_end_r[6]
    else:
        Req_avg = (par_mid[6] + par_end_l[6] + par_end_r[6]) / 3
        par_mid[6] = Req_avg
        par_end_l[6] = Req_avg
        par_end_r[6] = Req_avg


def save_tune_result(d, folder, filename):
    with open(os.path.join(folder, 'eigenmode', filename), 'w') as file:
        file.write(json.dumps(d, indent=4, separators=(',', ': ')))


def _per_variable(value, n_vars, what):
    """*value* (a number or a list) as one float per variable."""
    values = np.atleast_1d(np.asarray(value, dtype=float)).ravel()
    if values.size == 1:
        return [float(values[0])] * n_vars
    if values.size != n_vars:
        raise ValueError(f"uq_config: {what} has {values.size} values for {n_vars} "
                         f"variables; give one per variable, or a single value.")
    return [float(v) for v in values]


def perturbation_spec(uq_config, n_vars):
    """How a ``uq_config`` perturbs its variables: ``(kind, magnitudes)``.

    *kind* is ``'add'`` (the parameter becomes ``x + d``, in the parameter's own
    unit) or ``'mul'`` (``x * (1 + d)``, *d* a fraction). The magnitudes, one per
    variable, are ``delta``, or the second entry of ``perturbation_mode``; both
    may be given only if they agree. The default is ``'add'``, and ``delta``
    defaults to 0.01. Every UQ path (eigenmode, wakefield, multicell, tuning)
    reads the spread through this one function, so a config means the same
    thing in each. The config itself is not modified.
    """
    mode = uq_config.get('perturbation_mode')
    kind, mode_magnitude = 'add', None
    if mode is not None:
        if isinstance(mode, str):
            kind = mode
        else:
            mode = list(mode)
            if not mode:
                raise ValueError("uq_config['perturbation_mode'] is empty; use "
                                 "['add', d] or ['mul', d].")
            kind = mode[0]
            if len(mode) > 1:
                mode_magnitude = mode[1]
    kind = str(kind).strip().lower()
    if kind not in ('add', 'mul'):
        raise ValueError(f"uq_config['perturbation_mode'] must be 'add' (x + d) or "
                         f"'mul' (x * (1 + d)), got {kind!r}.")

    delta = uq_config.get('delta')
    if mode_magnitude is not None and delta is not None:
        a = _per_variable(mode_magnitude, n_vars, "perturbation_mode[1]")
        b = _per_variable(delta, n_vars, "'delta'")
        if not np.allclose(a, b):
            raise ValueError(
                f"uq_config gives the spread twice, as 'delta' = {delta!r} and in "
                f"'perturbation_mode' = {mode!r}, and they differ. Give it once: "
                f"'delta' for the size, and 'perturbation_mode': '{kind}' for the kind.")
    magnitude = mode_magnitude if mode_magnitude is not None else delta
    if magnitude is None:
        magnitude = 0.01
    return kind, _per_variable(magnitude, n_vars,
                               "'delta'" if mode_magnitude is None else "perturbation_mode[1]")


def expand_cells(cav: dict, cells):
    """
    Given shape['n_cells'], expand 'all' to every half-cell:
      ['cell1_l','cell1_r',...,'cellN_l','cellN_r']
    Or accept a single string or list.
    """
    N = cav.n_cells
    if isinstance(cells, str) and cells == 'all':
        return [f'cell{i}_{side}' for i in range(1, N + 1) for side in ('l', 'r')]
    if isinstance(cells, str):
        return [cells]
    return list(cells)


def apply_perturbation(base,
                       deltas: list,
                       perturbed_vars: list,
                       mode: str):
    """
    mode='add': x_new = x + δ
    mode='mul': x_new = x * (1 + δ)
    """
    P     = len(VAR_NAMES)
    N     = base.n_cells
    out   = {}
    for ii, delta in enumerate(deltas):
        cav    = copy.deepcopy(base)
        # one slot for the very left half-cell

        # choose apply function. Go through the model's accessors, not
        # cav.parameters[...], so a variable that is not a plain scalar slot
        # (a spline's 'p3_r' lives inside the control point [z, r]) perturbs too.
        for pvar, d in zip(perturbed_vars, delta):
            x = cav.get_tune_value(pvar)
            cav.set_tune_value(pvar, x + d if mode == 'add' else x * (1 + d))

        # rename
        new_name = f'{cav.name}_Q{ii}'
        cav.name = new_name
        cav.projectDir = cav.uq_dir
        out[new_name] = cav
    return out


HALF_CELL_COLS = ('A', 'B', 'a', 'b', 'Ri', 'L', 'Req')


def half_cell_free_variables(n_cells, variables):
    """The *free* random variables of a multicell cavity, honouring continuity.

    A half-cell array has ``2 * n_cells`` rows, but its entries are not all
    independent:

    - ``Req`` is shared by the two halves of a cell  -> one variable per cell
    - ``Ri`` is shared across an iris plane          -> one variable per plane,
      i.e. ``n_cells + 1`` of them (two apertures and ``n_cells - 1`` irises)
    - everything else is per half-cell               -> ``2 * n_cells`` variables

    Returns a list of ``(label, column, rows)``: perturbing a variable adds the
    same delta to every row it spans, so the constraints hold by construction.
    """
    spec = []
    for var in variables:
        if var not in HALF_CELL_COLS:
            raise ValueError(f'unknown half-cell variable {var!r}; '
                             f'expected one of {HALF_CELL_COLS}')
        col = HALF_CELL_COLS.index(var)
        if var == 'Req':
            for k in range(n_cells):
                spec.append((f'Req_cell{k + 1}', col, [2 * k, 2 * k + 1]))
        elif var == 'Ri':
            spec.append(('Ri_aperture_l', col, [0]))
            for k in range(1, n_cells):
                spec.append((f'Ri_iris{k}', col, [2 * k - 1, 2 * k]))
            spec.append(('Ri_aperture_r', col, [2 * n_cells - 1]))
        else:
            for row in range(2 * n_cells):
                side = 'l' if row % 2 == 0 else 'r'
                spec.append((f'{var}_cell{row // 2 + 1}_{side}', col, [row]))
    return spec


def perturb_half_cells(cav, config):
    """Perturb a multicell cavity's half-cells, one random variable per free entry.

    Returns ``({name: half_cell_array}, weights)``. Continuity is preserved by
    construction: shared entries (a cell's equator, an iris plane) move together,
    so no post-hoc projection is needed.
    """
    uq_config = config['uq_config']
    variables = uq_config['variables']
    if isinstance(variables, str):
        variables = [variables]

    kind, deltas_per_var = perturbation_spec(uq_config, len(variables))

    base = cav.half_cells()
    spec = half_cell_free_variables(cav.n_cells, variables)

    # a free variable inherits the bound of the geometry variable it came from
    bounds = []
    for var, bound in zip(variables, deltas_per_var):
        bounds.extend([bound] * sum(1 for s in spec if s[1] == HALF_CELL_COLS.index(var)))

    nodes, weights = generate_nodes(len(spec), bounds, uq_config['method'])

    out = {}
    for i, node in enumerate(nodes):
        hc = np.array(base, dtype=float)
        for (label, col, rows), d in zip(spec, node):
            for row in rows:
                if kind == 'add':
                    hc[row, col] += d
                else:
                    hc[row, col] *= (1 + d)
        out[f'{cav.name}_Q{i}'] = hc
    return out, np.atleast_2d(weights).T


def perturb_half_cells_independent(cav, config):
    """Paper-style multicell perturbation (Corno et al. / WEPB015): perturb **every
    half-cell independently** (so continuity at the shared irises/equators is
    violated), then enforce continuity by **averaging** the half-cells that meet
    at each seam — exactly how separately-manufactured dumb-bells are welded into
    a cavity.

    Returns ``(after, before, weights)``:

    - ``after``  — the seam-averaged half-cells (continuity restored); this is
      what gets solved,
    - ``before`` — the raw per-half-cell perturbations (continuity violated),
      kept so the before/after-continuity distributions can be compared
      (WEPB015 Fig. 4).

    Unlike :func:`perturb_half_cells` (which preserves continuity *by
    construction*, one random variable per shared DOF), this gives each half-cell
    its own random variable, so the averaging step genuinely narrows the spread.
    Use a Monte-Carlo design (``method=['normal', N]``) to get a distribution.
    """
    uq_config = config['uq_config']
    variables = uq_config['variables']
    if isinstance(variables, str):
        variables = [variables]

    kind, deltas_per_var = perturbation_spec(uq_config, len(variables))

    base = np.asarray(cav.half_cells(), dtype=float)
    n_rows = 2 * cav.n_cells
    cols = [HALF_CELL_COLS.index(v) for v in variables]

    # one independent random variable per (variable, half-cell row)
    bounds = []
    for b in deltas_per_var:
        bounds.extend([b] * n_rows)
    nodes, weights = generate_nodes(len(cols) * n_rows, bounds, uq_config['method'])

    # rows that share a DOF at a seam (Req halves of a cell, Ri across an iris)
    spec = half_cell_free_variables(cav.n_cells, variables)

    before, after = {}, {}
    for i, node in enumerate(nodes):
        hc = base.copy()
        vals = iter(np.asarray(node, dtype=float))
        for col in cols:
            for row in range(n_rows):
                d = next(vals)
                if kind == 'add':
                    hc[row, col] += d
                else:
                    hc[row, col] *= (1.0 + d)
        name = f'{cav.name}_Q{i}'
        before[name] = hc.copy()

        welded = hc.copy()
        for _label, col, rows in spec:
            if len(rows) > 1:
                r = np.asarray(rows)
                welded[r, col] = welded[r, col].mean()
        after[name] = welded

    return after, before, np.atleast_2d(weights).T


def half_cells_to_dataframe(perturbed):
    """Half-cell arrays -> a node table with columns ``A1, B1, ..., Req1, A2, ...``,
    one index per half-cell (left then right, across all cells)."""
    rows = []
    for name, hc in perturbed.items():
        hc = np.asarray(hc, dtype=float)
        row = {'name': name}
        for i, half in enumerate(hc, start=1):
            for col, var in enumerate(HALF_CELL_COLS):
                row[f'{var}{i}'] = half[col]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.set_index('name', inplace=True)
    return df


def generate_perturbed_shapes(shape: dict,
                              cells,
                              variables: list,
                              mode: list,
                              node_type: list):
    """
    High-level API: returns (shapes, weights).

    - cells: 'all' or list of 'cellX_l'/'cellX_r'
    - variables: subset of VAR_NAMES
    - bound: absolute delta bound
    - mode: 'add' or 'mul'
    - n: nodes per dimension (ignored by stroud3)
    - node_type: 'uniform','gauss_legendre','stroud3'
    """
    cell_list = expand_cells(shape, cells)
    cell_vars = [(c, v) for c in cell_list for v in variables]
    k = len(cell_vars)

    deltas, weights = generate_nodes(k, mode[1], node_type)

    shapes = apply_perturbation(shape, deltas, cell_vars, mode[0])

    return shapes, np.atleast_2d(weights).T


def perturb_geometry(cav, eigenmode_config):

    uq_config = eigenmode_config['uq_config']
    node_type = uq_config['method']

    uq_parameters = uq_config['variables']
    if isinstance(uq_parameters, str):
        uq_parameters = [uq_parameters]

    # One spread per variable, from 'delta' or perturbation_mode, read the same
    # way as on every other UQ path. (This path used to overwrite the magnitude
    # in perturbation_mode with 'delta', or with 0.01 when 'delta' was absent.)
    kind, config_deltas = perturbation_spec(uq_config, len(uq_parameters))

    if uq_config.get('cell', 'all') == 'all':
        # Ask the model which parameter slots each variable names. The old code
        # substring-matched the variable against parameter keys, which found
        # nothing for a spline's 'p3_r' (k = 0 -> ZeroDivisionError in the
        # quadrature) and matched the pillbox's 'L_bp' when asked for 'L'.
        perturbed_vars = []
        full_delta = []
        for i, k_var in enumerate(uq_parameters):
            for par in cav.expand_variable(k_var):
                perturbed_vars.append(par)
                full_delta.append(config_deltas[i])
    else:
        perturbed_vars = uq_parameters
        full_delta = config_deltas

    k = len(perturbed_vars)
    deltas, weights = generate_nodes(k, full_delta, node_type)
    perturbed_cavs_dict = apply_perturbation(cav, deltas, perturbed_vars, kind)

    return perturbed_cavs_dict, np.atleast_2d(weights).T


def enforce_continuity_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enforce:
      Req1==Req2, Req3==Req4, Req5==Req6, ...
      Ri2==Ri3, Ri4==Ri5, Ri6==Ri7, ...
    in a DataFrame with columns 'Req1'...'ReqN' and 'Ri1'...'RiN'.
    """
    df2 = df.copy()
    pat = re.compile(r'^(Req|Ri)(\d+|_[a-zA-Z0-9]+)$')

    # collect column names by var and index
    req = {}  # idx -> col
    ri  = {}
    for col in df2.columns:
        m = pat.match(col)
        if not m: continue
        var, idx = m.group(1), int(m.group(2))
        (req if 'Req' in var else ri)[idx] = col

    max_idx = max(req.keys() | ri.keys())

    # Equator: Req at odd indices paired with next
    for i in range(1, max_idx+1, 2):
        c1 = req.get(i)
        c2 = req.get(i+1)
        if c1 and c2:
            avg = 0.5*(df2[c1] + df2[c2])
            df2[c1] = avg
            df2[c2] = avg

    # Iris: Ri at even indices paired with next
    for i in range(2, max_idx+1, 2):
        c1 = ri.get(i)
        c2 = ri.get(i+1)
        if c1 and c2:
            avg = 0.5*(df2[c1] + df2[c2])
            df2[c1] = avg
            df2[c2] = avg

    return df2


def shapes_to_dataframe(cavs_dict):
    """
    Convert a list of perturbed-shape dicts into a DataFrame.

    Columns are named A1, B1, a1, ..., A2, B2, a2, ... etc.,
    where each half-cell (left then right) across all cells
    is assigned an increasing index.
    """
    if not cavs_dict:
        return pd.DataFrame()

    # Build a list of rows from each object's `.parameter` dict
    data = []
    for name, cav in cavs_dict.items():
        row = cav.parameters.copy()  # extract the parameter dictionary
        # Dielectric variables ('<material>:<field>') live outside `parameters`,
        # so add them explicitly or a UQ over eps_r / tube dimensions would
        # record - and spawn - nothing.
        getter = getattr(cav, 'dielectric_values', None)
        if callable(getter):
            row.update(getter())
        row['name'] = name  # optionally include the cavity name as a column
        data.append(row)

    # Convert to DataFrame
    df = pd.DataFrame(data)

    # Optionally set the name as index
    df.set_index('name', inplace=True)

    return df


def make_dirs_from_dict(d, current_dir):
    for key, val in d.items():
        if not os.path.exists(os.path.join(current_dir, key)):
            os.mkdir(os.path.join(current_dir, key))
            if type(val) == dict:
                make_dirs_from_dict(val, os.path.join(current_dir, key))
        elif val:
            make_dirs_from_dict(val, os.path.join(current_dir, key))
