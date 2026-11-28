from __future__ import annotations
from collections.abc import Sequence
from cavsim2d.geometry import Profile
from cavsim2d.models.base import Cavity
from cavsim2d.geometry.tangency import update_alpha
from cavsim2d.utils.printing import error
from cavsim2d.geometry.contours import elliptical_profile, DegenerateGeometry
import numpy as np
import os
from cavsim2d.utils.config_validation import require

class EllipticalCavityFlatTop(Cavity):
    uses_cell_suffixes = True
    def __init__(self, n_cells: int | None = None,
                 mid_cell: Sequence[float] | dict | None = None,
                 end_cell_left: Sequence[float] | None = None,
                 end_cell_right: Sequence[float] | None = None, beampipe: str = 'none',
                 name: str = 'cavity', color: str = 'k',
                 plot_label: str | None = None) -> None:
        """An elliptical cavity with a flat top (straight section) at the equator.

        Parameters
        ----------
        n_cells : int
            Number of cells.
        mid_cell, end_cell_left, end_cell_right : sequence of floats, **mm**
            The eight half-cell parameters ``[A, B, a, b, Ri, L, Req, l]`` — the
            same seven as :class:`EllipticalCavity` plus:

            - ``l`` : flat-top length, a straight segment inserted at the equator.
              The full cell length becomes ``2*L + l``.
        beampipe : {'none', 'left', 'right', 'both'}
            Which ends carry a beam pipe.
        name : str
            Cavity name (used for its output folder).

        Examples
        --------
        >>> ft = [42, 42, 12, 19, 35, 57.7, 103.353, 20]   # 20 mm flat top
        >>> EllipticalCavityFlatTop(1, ft, ft, ft, beampipe='both')
        """
        super().__init__()

        self.projectDir = None
        self.plot_label = plot_label
        self.name = name
        self.kind = 'elliptical cavity flat top'
        self.beampipe = beampipe
        self.color = color

        self.n_cells = n_cells
        self.cell_parameterisation = 'flattop'

        # Basic counters / containers
        self.n_modes = (n_cells + 1) if n_cells is not None else None
        self.n_modules = 1
        self.no_of_modules = 1

        # Handle the special case: mid_cell can be a dict with keys OC, OC_R, IC
        if isinstance(mid_cell, dict):
            end_cell_left = mid_cell['OC']
            end_cell_right = mid_cell['OC_R']
            mid_cell = mid_cell['IC']

        # Must have at least length = 8 in each cell‐parameter list
        require(mid_cell is not None and len(mid_cell) > 7,
                'Flattop cavity mid‐cells require at least 8 input parameters, with the 8th representing length (l).')
        if end_cell_left is not None:
            require(len(end_cell_left) > 7,
                    'Flattop cavity left end‐cells require at least 8 input parameters, with the 8th representing length (l).')
        if end_cell_right is not None:
            require(len(end_cell_right) > 7,
                    'Flattop cavity right end‐cells require at least 8 input parameters, with the 8th representing length (l).')

        # Truncate or pad to exactly 8 elements
        self.mid_cell = np.array(mid_cell)[:8]
        self.end_cell_left = np.array(end_cell_left)[:8] if end_cell_left is not None else self.mid_cell
        self.end_cell_right = np.array(end_cell_right)[:8] if end_cell_right is not None else self.mid_cell

        # Ensure end_cell_left / end_cell_right exist
        if end_cell_left is None:
            self.end_cell_left = self.mid_cell
        if end_cell_right is None:
            self.end_cell_right = self.end_cell_left

        # Unpack
        (self.A, self.B, self.a, self.b,
         self.Ri, self.L, self.Req, self.l) = self.mid_cell[:8]

        (self.A_el, self.B_el, self.a_el, self.b_el,
         self.Ri_el, self.L_el, self.Req_el, self.l_el) = self.end_cell_left[:8]

        (self.A_er, self.B_er, self.a_er, self.b_er,
         self.Ri_er, self.L_er, self.Req_er, self.l_er) = self.end_cell_right[:8]

        # Cavity length for the static heat load; the active length is the
        # active_length() hook, shared with the eigenmode Eacc.
        self.l_cavity = self.l_active + 8 * (self.L + self.l) * 1e-3

        # Build self.shape dictionary
        self.shape = {
            "IC": update_alpha(self.mid_cell[:8], self.cell_parameterisation),
            "OC": update_alpha(self.end_cell_left[:8], self.cell_parameterisation),
            "OC_R": update_alpha(self.end_cell_right[:8], self.cell_parameterisation),
            "BP": beampipe,
            "n_cells": self.n_cells,
            "CELL PARAMETERISATION": self.cell_parameterisation,
            "kind": self.kind,
            "geo_file": None
        }

        self.get_geometric_parameters()

    def create(self, n_cells=None, beampipe=None, mode=None):
        """Build this cavity's geometry.

        ``mode`` is accepted for signature compatibility with the other models and
        with the tuner, which passes ``mode='tune'``. The flat top has no
        quarter-cell writer, so — like the pillbox — it tunes on the full geometry
        instead. (The parameter used to be named ``tune``, so the tuner's
        ``mode=`` keyword raised a TypeError that ``tune_function`` then reported
        as "degenerate geometry".)
        """
        if n_cells is None:
            n_cells = self.n_cells
        if beampipe is None:
            beampipe = self.beampipe

        if self.projectDir:
            # Create cavity directory directly inside project folder
            self.self_dir = os.path.join(self.projectDir, self.name)
            geo_dir = os.path.join(self.self_dir, 'geometry')
            os.makedirs(geo_dir, exist_ok=True)
            self.uq_dir = os.path.join(self.self_dir, 'uq')

            self.geo_filepath = os.path.join(geo_dir, 'geodata.geo')
            self.write_geometry(self.parameters, n_cells, beampipe,
                                write=self.geo_filepath)
            # model.json, which Study.load rebuilds the cavity from.
            self._write_geometry_snapshot()

    def write_geometry(self, parameters, n_cells, BP, write=None, **kwargs):
        """Write the contour as a gmsh ``.geo`` file.

        The file is written from the same contour builder as :meth:`profile`, so it
        holds the geometry the solver meshes: exact ellipse arcs, with each flat
        top a straight segment across the equator.

        Parameters
        ----------
        parameters : dict
            Suffixed cell parameters, ``A_m`` ... ``l_er`` [mm].
        n_cells : int
            Number of cells.
        BP : str
            Beam pipes: ``'left'``, ``'right'``, ``'both'`` or ``'none'``.
        write : str, optional
            Path of the ``.geo`` file. Nothing is written without it.
        **kwargs
            Ignored. Accepted so that every model's writer takes the same call.

        Returns
        -------
        str or None
            *write*, or ``None`` when nothing was written: no path given, or a
            degenerate parameter set (reported as an error).
        """
        if not write:
            return None
        names = ('A', 'B', 'a', 'b', 'Ri', 'L', 'Req', 'l')
        cells = {suf: [float(parameters[f'{n}_{suf}']) * 1e-3 for n in names]
                 for suf in ('m', 'el', 'er')}
        try:
            prof = elliptical_profile(cells['m'], cells['el'], cells['er'], int(n_cells), BP,
                                      flattop=True, name='elliptical_flattop',
                                      beampipe_length=getattr(self, 'beampipe_length', None))
        except (DegenerateGeometry, ValueError):
            error('Parameter set leads to degenerate geometry.')
            return None
        return self._chained(prof).write_geo(write, parameters)

    def active_length(self):
        """``n_cells * (2 L_m + l_m)`` [mm]: each cell's two half-cells and its flat.
        The eigenmode ``Eacc`` used to be normalised to ``2 * n_cells * L_m``,
        leaving the flats out, which overstated ``Eacc`` (and understated
        ``Epk/Eacc`` and ``Bpk/Eacc``) by the flat's share of the cell."""
        p = getattr(self, 'parameters', None) or {}
        L_m = p.get('L_m', getattr(self, 'L', None))
        l_m = p.get('l_m', getattr(self, 'l', 0.0))
        if L_m is None:
            return None
        return self.n_cells * (2 * float(L_m) + float(l_m or 0.0))

    def _cell_length_m(self):
        """Mid-cell axial length, metres: the half-cell plus the flat top,
        ``2*L_m + l_m``."""
        return (2 * self.parameters['L_m'] + self.parameters['l_m']) * 1e-3

    def profile(self, beampipe_length: float | None = None) -> Profile | None:
        """Meridian boundary as a unified :class:`Profile` (metres) — the native
        netgen.occ path, with exact ellipse arcs and the flat top as a straight
        segment across the equator.

        *beampipe_length* (**metres**) overrides the pipe at each open end; see
        :meth:`EllipticalCavity.profile`.

        Shares the contour builder with :class:`EllipticalCavity`; the only
        difference is the trailing flat-top length ``l`` on each cell. Returns
        ``None`` on a degenerate parameter set so the gmsh writer reports it.
        """
        names = ('A', 'B', 'a', 'b', 'Ri', 'L', 'Req', 'l')
        try:
            cells = {suf: [float(self.parameters[f'{n}_{suf}']) * 1e-3 for n in names]
                     for suf in ('m', 'el', 'er')}
        except (KeyError, TypeError, ValueError):
            return None
        if beampipe_length is None:
            # like EllipticalCavity.profile: an explicit length wins, then the
            # cavity's own, then the builder's 2 * L_m default
            beampipe_length = getattr(self, 'beampipe_length', None)
        try:
            prof = elliptical_profile(cells['m'], cells['el'], cells['er'],
                                      self.n_cells, self.beampipe,
                                      flattop=True, name='elliptical_flattop',
                                      beampipe_length=beampipe_length)
            return self._chained(prof)
        except (DegenerateGeometry, ValueError):
            return None

    def get_geometric_parameters(self):
        parameter_names = ["A", "B", "a", "b", "Ri", "L", "Req", "l"]
        shape_keys = {"IC": 'm', "OC": 'el', "OC_R": 'er'}

        for key in shape_keys.keys():
            values = self.shape[key]
            for name, value in zip(parameter_names, values):
                self.parameters[f"{name}_{shape_keys[key]}"] = value
    def rebuild(self, parameters, beampipe=None):
        """A fresh flat-top cavity from a suffixed parameter dict (adds the flat length `l`)."""
        names = ('A', 'B', 'a', 'b', 'Ri', 'L', 'Req', 'l')
        cells = [np.array([float(parameters[f'{n}_{suf}']) for n in names])
                 for suf in ('m', 'el', 'er')]
        return EllipticalCavityFlatTop(
            n_cells=self.n_cells,
            mid_cell=cells[0], end_cell_left=cells[1], end_cell_right=cells[2],
            beampipe=self.beampipe if beampipe is None else beampipe,
            name=self.name,
            color=self.color,
            plot_label=self.plot_label,
        )



