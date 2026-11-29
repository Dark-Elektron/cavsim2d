"""A backend-agnostic meridian profile for axisymmetric structures.

A :class:`Profile` is the *blueprint*: an ordered, closed list of boundary
segments (straight lines and circular arcs) in the (z, r) meridian plane, each
tagged with a boundary name (``'AXI'`` the axis, ``'PEC'`` a conducting wall,
``'PMC'`` a symmetry / aperture plane). ``mesh()`` builds it natively with
netgen.occ — exact conic edges, no gmsh round-trip, no ``.geo`` file — and the
solver only ever sees the resulting boundary-tagged mesh.

Coordinates are in metres (the mesh scale the solver expects).

Example (a box)::

    p = (Profile()
         .start(0, 0)
         .line_to(0, 0.1, 'PMC')     # up the left plane
         .line_to(0.2, 0.1, 'PEC')   # along the wall
         .line_to(0.2, 0, 'PMC')     # down the right plane
         .close('AXI'))              # back along the axis
    mesh = p.mesh(maxh=0.02, order=3)
"""
import warnings
from cavsim2d.utils.printing import CavsimWarning

import numpy as np
from scipy.interpolate import BSpline
from scipy.special import comb


class MaterialRegion:
    """An axisymmetric sub-domain of a :class:`Profile` carrying its own material.

    Two shapes are expressible. ``z=(z0, z1), r=(r0, r1)`` gives a rectangular
    ring — an annular cylinder in 3D — covering ceramic windows, dielectric liners
    and absorber rings. ``points=[(z, r), ...]`` gives an arbitrary closed polygon,
    which revolves into a solid of revolution: a triangle becomes a **cone**, the
    shape a beam-tube HOM absorber actually takes (Marhauser, SRF2015 THPB003 — a
    conical absorber reflects far less than a flat ring above waveguide cutoff).
    Coordinates are in metres, like the rest of the profile.

    The region is *clipped* to the profile it is added to, so it may be specified
    generously (e.g. ``r=(0.09, 1.0)`` for "everything outside r = 90 mm"); only
    the part inside the cavity becomes a sub-domain.

    ``z`` and ``r`` are always the region's bounding box, whichever way it was
    built, so consumers that only need an extent keep working.
    """

    def __init__(self, material, z=None, r=None, color=(1.0, 1.0, 0.0), points=None):
        self.material = str(material)
        # OCC face colour (r, g, b), default yellow — carried onto the meshed
        # face so the region shows up when the geometry/mesh is drawn.
        self.color = tuple(float(c) for c in color)
        if points is not None:
            if z is not None or r is not None:
                raise ValueError(
                    f"region {self.material!r}: give either 'points' or 'z'/'r', "
                    "not both.")
            pts = [(float(a), float(b)) for a, b in points]
            if len(pts) > 1 and pts[0] == pts[-1]:
                pts = pts[:-1]                      # an explicit closing vertex
            if len(pts) < 3:
                raise ValueError(
                    f"region {self.material!r}: 'points' needs at least 3 distinct "
                    f"(z, r) vertices, got {len(pts)}.")
            if any(b < 0 for _, b in pts):
                raise ValueError(
                    f"region {self.material!r} has a vertex at r < 0; the meridian "
                    "plane is r >= 0.")
            # Twice the signed area. Counter-clockwise is forced so the OCC face
            # matches the rectangle path: a clockwise wire is the classic way to
            # make netgen's Glue fail silently.
            n = len(pts)
            area2 = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
                        for i in range(n))
            if abs(area2) < 1e-30:
                raise ValueError(
                    f"region {self.material!r}: 'points' encloses zero area.")
            self.points = pts if area2 > 0 else pts[::-1]
            self._is_rect = False
            self.z = (min(a for a, _ in pts), max(a for a, _ in pts))
            self.r = (min(b for _, b in pts), max(b for _, b in pts))
            return
        if z is None or r is None:
            raise ValueError(
                f"region {self.material!r}: give 'z' and 'r', or 'points'.")
        if len(z) != 2 or len(r) != 2:
            raise ValueError("region 'z' and 'r' must each be a (lo, hi) pair, "
                             f"got z={z!r}, r={r!r}.")
        self.z = (float(min(z)), float(max(z)))
        self.r = (float(min(r)), float(max(r)))
        self._is_rect = True
        self.points = [(self.z[0], self.r[0]), (self.z[1], self.r[0]),
                       (self.z[1], self.r[1]), (self.z[0], self.r[1])]
        if self.z[0] == self.z[1] or self.r[0] == self.r[1]:
            raise ValueError(
                f"region {self.material!r} has zero extent (z={self.z}, r={self.r}); "
                "a material region needs a non-degenerate z and r span, in metres.")
        if self.r[0] < 0:
            raise ValueError(f"region {self.material!r} has r < 0 ({self.r}); the "
                             "meridian plane is r >= 0.")

    def __repr__(self):
        if self._is_rect:
            return f"MaterialRegion({self.material!r}, z={self.z}, r={self.r})"
        return f"MaterialRegion({self.material!r}, points={self.points})"

    def translated(self, dz):
        """A copy of this region shifted by *dz* along z.

        Needed when a profile is concatenated downstream of another
        (:meth:`Profile.then`): the region has to travel with the wall it
        belongs to, or a beam-line absorber would stay behind at the origin.
        """
        if self._is_rect:
            return MaterialRegion(self.material,
                                  z=(self.z[0] + dz, self.z[1] + dz), r=self.r,
                                  color=self.color)
        return MaterialRegion(self.material, color=self.color,
                              points=[(z + dz, r) for z, r in self.points])

    def renamed(self, material):
        """A copy of this region carrying a different material name."""
        if self._is_rect:
            return MaterialRegion(material, z=self.z, r=self.r, color=self.color)
        return MaterialRegion(material, color=self.color, points=list(self.points))

    def edges(self):
        """The region outline as a list of ``((z0, r0), (z1, r1))`` line segments."""
        c = self.points
        n = len(c)
        return [(c[i], c[(i + 1) % n]) for i in range(n)]

    def contains(self, z, r):
        """Is *(z, r)* inside the region? Even-odd ray casting on the outline."""
        if not (self.z[0] <= z <= self.z[1] and self.r[0] <= r <= self.r[1]):
            return False
        if self._is_rect:
            return True
        inside = False
        for (z0, r0), (z1, r1) in self.edges():
            if (r0 > r) != (r1 > r):
                zc = z0 + (r - r0) * (z1 - z0) / (r1 - r0)
                if z < zc:
                    inside = not inside
        return inside

    def boundary_distance(self, q):
        """Distance from point *q* to the region's outline."""
        return min(Profile._point_segment_distance(q, a, b) for a, b in self.edges())

    def to_occ_face(self):
        """A netgen.occ Face covering the region (before clipping to the profile)."""
        # Deferred: netgen is an optional heavy dependency.
        from netgen.occ import WorkPlane
        if self._is_rect:
            return (WorkPlane().MoveTo(self.z[0], self.r[0])
                    .Rectangle(self.z[1] - self.z[0], self.r[1] - self.r[0]).Face())
        wp = WorkPlane().MoveTo(*self.points[0])
        for zv, rv in self.points[1:]:
            wp = wp.LineTo(zv, rv)
        return wp.Close().Face()


class Profile:
    #: Material name given to whatever is left after every region is cut out.
    #: Matches the ``Physical Surface("Domain")`` the gmsh writers emit.
    default_material = 'Domain'

    def __init__(self, name='profile'):
        self.name = name
        self._pts = []      # ordered boundary points [(z, r), ...]
        self._segs = []     # [{'kind','i0','i1','name', ('mid')}, ...]
        self._regions = []  # [MaterialRegion, ...] — sub-domains, see add_region

    # -- construction -------------------------------------------------------

    def start(self, z, r):
        """Set the starting point of the contour."""
        self._pts = [(float(z), float(r))]
        self._segs = []
        return self

    def line_to(self, z, r, boundary):
        """Straight segment from the current point to (z, r), tagged *boundary*.

        A move to the current point adds nothing: a segment of zero length bounds
        nothing, and OCC kills the process on one instead of raising. Models
        produce them for a zero dimension, e.g. a multicell :class:`Pillbox` with no
        drift between its cells.
        """
        if self._coincides(self._pts[-1], (z, r)):
            return self
        i0 = len(self._pts) - 1
        self._pts.append((float(z), float(r)))
        self._segs.append({'kind': 'line', 'i0': i0, 'i1': i0 + 1, 'name': boundary})
        return self

    @staticmethod
    def _coincides(p, q, tol=1e-12):
        """Whether two points [m] are the same to within *tol* metres."""
        return abs(float(p[0]) - float(q[0])) <= tol and abs(float(p[1]) - float(q[1])) <= tol

    def arc_to(self, z, r, through, boundary):
        """Circular arc from the current point to (z, r) passing through the
        point ``through=(z_m, r_m)``, tagged *boundary*."""
        i0 = len(self._pts) - 1
        self._pts.append((float(z), float(r)))
        self._segs.append({'kind': 'arc', 'i0': i0, 'i1': i0 + 1,
                           'name': boundary, 'mid': (float(through[0]), float(through[1]))})
        return self

    def circle_arc_to(self, z, r, center, boundary):
        """Circular arc from the current point to (z, r) about ``center``.

        The short sweep is taken (every arc in the supported geometries is < pi).
        Exact: the arc midpoint is placed on the circle and the segment is built
        as a three-point ``ArcOfCircle``.
        """
        p0 = self._pts[-1]
        cz, cr = float(center[0]), float(center[1])
        radius = np.hypot(p0[0] - cz, p0[1] - cr)
        a0 = np.arctan2(p0[1] - cr, p0[0] - cz)
        a1 = np.arctan2(r - cr, z - cz)
        dt = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi     # short sweep, in (-pi, pi]
        am = a0 + dt / 2.0
        mid = (cz + radius * np.cos(am), cr + radius * np.sin(am))
        return self.arc_to(z, r, through=mid, boundary=boundary)

    def ellipse_arc_to(self, z, r, center, semi_z, semi_r, boundary):
        """Exact elliptical arc from the current point to (z, r).

        The arc lies on the ellipse centred at ``center=(zc, rc)`` with
        semi-axis ``semi_z`` along z and ``semi_r`` along r. The short sweep
        between the two endpoints is taken. Built with OCC's exact conic
        (``Ellipse(...).Trim(t0, t1).Edge()``) — no polyline approximation.
        """
        i0 = len(self._pts) - 1
        self._pts.append((float(z), float(r)))
        self._segs.append({'kind': 'ellipse', 'i0': i0, 'i1': i0 + 1, 'name': boundary,
                           'center': (float(center[0]), float(center[1])),
                           'semi_z': float(semi_z), 'semi_r': float(semi_r)})
        return self

    def spline_to(self, poles, boundary, kind='bspline', degree=3):
        """Free-form spline from the current point through ``poles``.

        ``poles`` are the *control* points after the current one; the last is the
        segment's end point. The current point is the first pole, so the curve
        starts and ends on the contour (both curve types are clamped) but need not
        pass through the interior poles — the same convention as gmsh's ``BSpline``
        and ``Bezier``. ``kind`` is ``'bspline'`` or ``'bezier'``.
        """
        kind = kind.lower()
        if kind not in ('bspline', 'bezier'):
            raise ValueError(f"spline kind must be 'bspline' or 'bezier', got {kind!r}")
        poles = [(float(z), float(r)) for z, r in poles]
        if len(poles) < 2:
            raise ValueError('a spline segment needs at least two poles')
        i0 = len(self._pts) - 1
        self._pts.append(poles[-1])
        self._segs.append({'kind': 'spline', 'i0': i0, 'i1': i0 + 1, 'name': boundary,
                           'interior': poles[:-1], 'spline_kind': kind,
                           'degree': int(degree)})
        return self

    # -- chaining -----------------------------------------------------------

    def _replay_segment(self, dst, seg, pts, dz):
        """Re-emit *seg* (of this profile) onto *dst*, translated by ``dz`` in z."""
        z1, r1 = pts[seg['i1']]
        z1 += dz
        k, name = seg['kind'], seg['name']
        if k == 'line':
            dst.line_to(z1, r1, name)
        elif k == 'arc':
            mz, mr = seg['mid']
            dst.arc_to(z1, r1, through=(mz + dz, mr), boundary=name)
        elif k == 'ellipse':
            cz, cr = seg['center']
            dst.ellipse_arc_to(z1, r1, center=(cz + dz, cr),
                               semi_z=seg['semi_z'], semi_r=seg['semi_r'], boundary=name)
        elif k == 'spline':
            poles = [(pz + dz, pr) for pz, pr in seg['interior']] + [(z1, r1)]
            dst.spline_to(poles, name, kind=seg['spline_kind'], degree=seg['degree'])
        else:
            raise ValueError(f'cannot chain segment kind {k!r}')

    def chained(self, n, spacing=None):
        """A new :class:`Profile` of *n* copies of this cavity chained end-to-end.

        The internal end-apertures are dropped and adjacent beam pipes merge into
        the inter-cavity drift, so a module is one connected vacuum region capped by
        a single aperture at each end (a chain of cavities with ``beampipe='both'``
        connects through a drift of length ``2 * L_bp``; with ``beampipe='none'`` the
        cells butt directly). Requires the standard axis-to-axis meridian this
        package builds — an aperture from the axis, the ``PEC`` wall, a closing
        aperture back to the axis, then the ``AXI`` return. ``n <= 1`` returns self.

        Parameters
        ----------
        n : int
            Number of copies chained into the module.
        spacing : float or sequence of float, optional
            Inter-cavity straight-drift length(s), **iris-to-iris, in metres**. When
            given, the internal beam-pipe stubs are *disregarded* — the right stub of
            each left copy and the left stub of each right copy are dropped — and the
            gap between adjacent cavity bodies is set to exactly ``spacing``, so
            the drift can be controlled (and optimised) independently of the base
            cavity's own beam-pipe length. A single value sets every gap; a sequence
            sets each of the ``n - 1`` gaps individually and must then have length
            ``n - 1``. ``None`` (default) keeps both stubs, i.e. the drift is the base
            cavity's ``2 * L_bp`` — identical to the un-parameterised chaining. The two
            module-end stubs are always kept.
        """
        n = int(n)
        if n <= 1:
            return self
        pts, segs = self._pts, self._segs
        if len(segs) < 3:
            raise ValueError('profile too simple to chain (need aperture/wall/aperture).')
        left_ap, right_ap, axi = segs[0], segs[-2], segs[-1]
        wall = segs[1:-2]
        if abs(pts[left_ap['i0']][1]) > 1e-9 or abs(pts[right_ap['i1']][1]) > 1e-9:
            raise ValueError('chained() needs the standard axis-to-axis meridian.')
        z_start = pts[left_ap['i1']][0]        # top of the left aperture (wall start)
        z_end = pts[right_ap['i0']][0]         # top of the right aperture (wall end)
        Ri = pts[left_ap['i1']][1]             # beam-pipe / iris radius (left)
        Ri_r = pts[right_ap['i0']][1]          # beam-pipe / iris radius (right)

        # Split the wall into  [left stub | core | right stub].  A "stub" is the
        # leading / trailing run of horizontal ``line`` segments at the beam-pipe
        # radius (the straight beam pipe); the core is the cavity body between the
        # irises.  Only strip when the body actually rises above the beam pipe
        # (``Ri < max wall radius``), so a bare tube — e.g. a circular waveguide,
        # whose whole wall is a horizontal barrel — keeps its wall as the core.
        wall_r = [pts[s['i0']][1] for s in wall] + [pts[s['i1']][1] for s in wall]
        strip = wall and (max(wall_r) - max(Ri, Ri_r) > 1e-9)

        def _hstub(seg, r):
            return (seg['kind'] == 'line'
                    and abs(pts[seg['i0']][1] - r) < 1e-9
                    and abs(pts[seg['i1']][1] - r) < 1e-9)

        lo, hi = 0, len(wall)
        if strip:
            while lo < hi and _hstub(wall[lo], Ri):
                lo += 1
            while hi > lo and _hstub(wall[hi - 1], Ri_r):
                hi -= 1
        core = wall[lo:hi] or wall              # never strip the body to nothing
        if core is wall:
            lo, hi = 0, len(wall)
        z_core0 = pts[core[0]['i0']][0]         # left-iris z of the body
        z_core1 = pts[core[-1]['i1']][0]        # right-iris z of the body
        core_len = z_core1 - z_core0
        left_stub = z_core0 - z_start
        right_stub = z_end - z_core1

        # Inter-cavity gap length(s).
        if spacing is None:
            gaps = [left_stub + right_stub] * (n - 1)   # keep both stubs (default)
        else:
            try:
                gaps = [float(g) for g in spacing]
            except TypeError:
                gaps = [float(spacing)]
            if len(gaps) == 1:
                gaps = gaps * (n - 1)
            if len(gaps) != n - 1:
                raise ValueError(
                    'spacing list must have one entry per inter-cavity gap: its length '
                    'must equal chain - 1 == %d, but got %d.' % (n - 1, len(gaps)))
            if any(g < 0 for g in gaps):
                raise ValueError('spacing must be non-negative.')

        stub_name = wall[0]['name'] if lo > 0 else core[0]['name']
        p = Profile(self.name)
        p.start(pts[left_ap['i0']][0], 0.0)
        p.line_to(z_start, Ri, left_ap['name'])                 # left aperture
        cursor = z_start
        if left_stub > 1e-12:                                   # left module-end stub
            cursor = z_core0
            p.line_to(cursor, Ri, stub_name)
        for c in range(n):
            dz = cursor - z_core0
            for s in core:
                self._replay_segment(p, s, pts, dz)
            cursor += core_len
            if c < n - 1 and gaps[c] > 1e-12:                   # inter-cavity drift
                cursor += gaps[c]
                p.line_to(cursor, Ri, stub_name)
            elif c < n - 1:
                cursor += gaps[c]                               # zero-length: butt
        if right_stub > 1e-12:                                  # right module-end stub
            cursor += right_stub
            p.line_to(cursor, Ri_r, wall[-1]['name'] if hi < len(wall) else stub_name)
        p.line_to(cursor, 0.0, right_ap['name'])                # right aperture
        p.close(axi['name'])
        return p

    # -- concatenation ------------------------------------------------------

    def _meridian_parts(self):
        """``(left_aperture, wall, right_aperture, axis)`` of a standard meridian.

        Every profile this package builds runs axis -> up the left aperture ->
        along the wall -> down the right aperture -> back along the axis. The
        concatenation and chaining code both need that decomposition, and both
        need it to fail loudly rather than silently mis-slice a contour that was
        drawn some other way.
        """
        segs = self._segs
        if len(segs) < 3:
            raise ValueError(
                f"profile {self.name!r} is too simple to concatenate: it needs an "
                "aperture, a wall and a closing aperture.")
        left_ap, right_ap, axi = segs[0], segs[-2], segs[-1]
        if (abs(self._pts[left_ap['i0']][1]) > 1e-9
                or abs(self._pts[right_ap['i1']][1]) > 1e-9):
            raise ValueError(
                f"profile {self.name!r} is not the standard axis-to-axis meridian "
                "(it must start and end on r = 0), so it cannot be concatenated.")
        return left_ap, segs[1:-2], right_ap, axi

    def wall_span(self):
        """``(z_start, z_end)`` of the wall — the two aperture tops, in metres.

        This is the span :meth:`then` joins on, so a caller that needs to know
        where a concatenated profile put each device (to move a material region
        with it, say) can work it out without re-deriving the translation.
        """
        left_ap, _, right_ap, _ = self._meridian_parts()
        return self._pts[left_ap['i1']][0], self._pts[right_ap['i0']][0]

    def then(self, other, gap=0.0, name=None, allow_step=False):
        """A new :class:`Profile` with *other* concatenated downstream of this one.

        This is the geometric half of building a beam line out of separate
        devices: a beam pipe, a bellows, a cavity, another bellows. The two inner
        apertures vanish and the walls join, so the result is one connected vacuum
        region capped by a single aperture at each end — exactly what
        :meth:`chained` produces for repeats of one cavity, but for two *different*
        structures.

        Unlike :meth:`chained`, nothing is stripped: each device keeps whatever
        beam pipe its own parameterisation carries. Drift between devices is
        therefore explicit — either a :class:`~cavsim2d.models.beampipe.Beampipe`
        element of its own, or *gap*.

        Parameters
        ----------
        other : Profile
            The downstream profile. It is translated so its wall begins where this
            one's ends (plus *gap*); its own z origin is irrelevant.
        gap : float, optional
            Straight drift inserted between the two walls, in metres, at this
            profile's downstream radius. Default 0 (the walls butt).
        name : str, optional
            Name for the result. Defaults to ``'<self>+<other>'``.
        allow_step : bool, optional
            Set True when a step at this junction is intended, to suppress the
            mismatch warning. Default False.

        Notes
        -----
        Where the two bores differ the junction is closed with an abrupt radial
        step — a legitimate geometry — and a :class:`UserWarning` reports where
        it is and how big it is, so an unintended one is visible rather than
        silently built. A gradual change of aperture is made with a
        :class:`~cavsim2d.models.taper.Taper`.

        Material regions travel with their wall.
        """
        if not isinstance(other, Profile):
            raise TypeError(f'can only concatenate a Profile, got {type(other).__name__}')
        gap = float(gap)
        if gap < 0:
            raise ValueError('gap must be non-negative')

        l_ap, wall, r_ap, axi = self._meridian_parts()
        o_l_ap, o_wall, o_r_ap, _ = other._meridian_parts()
        if not wall or not o_wall:
            raise ValueError('cannot concatenate a profile that has no wall segments.')

        dup = {r.material for r in self._regions} & {r.material for r in other._regions}
        if dup:
            raise ValueError(
                f"both profiles carry a material region named {sorted(dup)!r}; "
                "material names must be unique across a concatenated profile "
                "(an Assembly prefixes them with the element label).")

        z_join = self._pts[r_ap['i0']][0]        # downstream end of this wall
        r_join = self._pts[r_ap['i0']][1]
        o_z0 = other._pts[o_l_ap['i1']][0]       # upstream end of other's wall
        o_r0 = other._pts[o_l_ap['i1']][1]
        dz = (z_join + gap) - o_z0
        join_name = wall[-1]['name']

        if abs(o_r0 - r_join) > 1e-9 and not allow_step:
            warnings.warn(
                f'aperture mismatch joining {other.name!r} onto {self.name!r}: '
                f'{self.name!r} ends at r = {r_join * 1e3:.6g} mm but '
                f'{other.name!r} starts at r = {o_r0 * 1e3:.6g} mm, so the '
                f'junction at z = {(z_join + gap) * 1e3:.6g} mm is closed with '
                f'an abrupt radial step of {abs(o_r0 - r_join) * 1e3:.6g} mm. '
                'If that is intended, pass allow_step=True to silence this; if '
                f'not, insert a Taper(R_left={r_join * 1e3:.6g}, '
                f'R_right={o_r0 * 1e3:.6g}, L=...) between them.',
                CavsimWarning, stacklevel=2)

        p = Profile(name or f'{self.name}+{other.name}')
        p.start(*self._pts[l_ap['i0']])
        self._replay_segment(p, l_ap, self._pts, 0.0)
        for s in wall:
            self._replay_segment(p, s, self._pts, 0.0)
        if gap > 1e-12:
            p.line_to(z_join + gap, r_join, join_name)
        if abs(o_r0 - r_join) > 1e-12:                   # radial step at the junction
            p.line_to(z_join + gap, o_r0, join_name)
        for s in o_wall:
            other._replay_segment(p, s, other._pts, dz)
        other._replay_segment(p, o_r_ap, other._pts, dz)
        p.close(axi['name'])

        p._regions = ([reg.translated(0.0) for reg in self._regions]
                      + [reg.translated(dz) for reg in other._regions])
        return p

    # -- spline helpers -----------------------------------------------------

    @classmethod
    def _spline_poles(cls, seg, pts):
        """Full control polygon: start point, interior poles, end point."""
        return [pts[seg['i0']]] + list(seg['interior']) + [pts[seg['i1']]]

    @staticmethod
    def _clamped_uniform_knots(n_poles, degree):
        """Knot vector of a clamped uniform B-spline (what OCC and gmsh both use)."""
        n_internal = n_poles - degree - 1
        internal = list(np.arange(1, n_internal + 1) / (n_internal + 1)) if n_internal > 0 else []
        return np.array([0.0] * (degree + 1) + internal + [1.0] * (degree + 1))

    @classmethod
    def _spline_degree(cls, seg, pts):
        return min(seg['degree'], len(cls._spline_poles(seg, pts)) - 1)

    @staticmethod
    def _insert_knot(knots, poles, degree, u):
        """Boehm's algorithm: insert knot *u* once, leaving the curve unchanged."""
        k = int(np.searchsorted(knots, u, side='right')) - 1
        new = list(poles[:k - degree + 1])
        for i in range(k - degree + 1, k + 1):
            denom = knots[i + degree] - knots[i]
            a = 0.0 if denom == 0 else (u - knots[i]) / denom
            new.append((1.0 - a) * poles[i - 1] + a * poles[i])
        new.extend(poles[k:])
        return np.insert(knots, k + 1, u), np.array(new)

    @classmethod
    def _bspline_to_bezier(cls, poles, degree):
        """Split a clamped uniform B-spline into its exact Bezier segments.

        netgen's ``BSplineCurve`` builds an *unclamped* uniform B-spline, which
        does not start or end at the outer poles, so it cannot be used directly.
        Raising every internal knot to multiplicity ``degree`` (Boehm insertion)
        decomposes the very same curve into Bezier arcs, which netgen represents
        exactly — no approximation, and the endpoints land back on the contour.
        """
        poles = np.asarray(poles, dtype=float)
        knots = cls._clamped_uniform_knots(len(poles), degree)
        for u in sorted({float(k) for k in knots if 0.0 < k < 1.0}):
            while int(np.sum(np.isclose(knots, u))) < degree:
                knots, poles = cls._insert_knot(knots, poles, degree, u)
        n_seg = (len(poles) - 1) // degree
        return [poles[i * degree: i * degree + degree + 1] for i in range(n_seg)]

    @classmethod
    def _spline_points(cls, seg, pts, n=48):
        """Sample points along a spline segment (for boundary matching)."""
        poles = np.asarray(cls._spline_poles(seg, pts), dtype=float)
        u = np.linspace(0.0, 1.0, n)
        if seg['spline_kind'] == 'bezier':
            m = len(poles) - 1
            k = np.arange(m + 1)
            basis = comb(m, k)[None, :] * (u[:, None] ** k[None, :]) * ((1 - u)[:, None] ** (m - k)[None, :])
            return [tuple(p) for p in basis @ poles]
        deg = cls._spline_degree(seg, pts)
        knots = cls._clamped_uniform_knots(len(poles), deg)
        return [tuple(p) for p in BSpline(knots, poles, deg)(u)]

    # -- ellipse helpers ----------------------------------------------------

    @staticmethod
    def _ellipse_frame(semi_z, semi_r):
        """Return (major, minor, xdir) with major >= minor; xdir is the unit
        direction of the major axis in the (z, r) plane."""
        if semi_z >= semi_r:
            return semi_z, semi_r, (1.0, 0.0)
        return semi_r, semi_z, (0.0, 1.0)

    @classmethod
    def _ellipse_param(cls, p, center, major, minor, xdir):
        """Parameter t with P = C + major*cos(t)*xdir + minor*sin(t)*ydir."""
        ux, uy = xdir
        vx, vy = -uy, ux                       # ydir = xdir rotated +90 deg
        dz, dr = p[0] - center[0], p[1] - center[1]
        du = (dz * ux + dr * uy) / major
        dv = (dz * vx + dr * vy) / minor
        return np.arctan2(dv, du)

    @classmethod
    def _ellipse_span(cls, seg, pts):
        """(center, major, minor, xdir, t_lo, t_hi) for an ellipse segment,
        taking the short sweep between its endpoints."""
        c = seg['center']
        major, minor, xdir = cls._ellipse_frame(seg['semi_z'], seg['semi_r'])
        t0 = cls._ellipse_param(pts[seg['i0']], c, major, minor, xdir)
        t1 = cls._ellipse_param(pts[seg['i1']], c, major, minor, xdir)
        dt = t1 - t0
        while dt <= -np.pi:
            dt += 2 * np.pi
        while dt > np.pi:
            dt -= 2 * np.pi
        t_lo, t_hi = (t0, t0 + dt) if dt >= 0 else (t0 + dt, t0)
        return c, major, minor, xdir, t_lo, t_hi

    @classmethod
    def _ellipse_points(cls, seg, pts, n=24):
        """Sample points along an ellipse segment, ordered from ``i0`` to ``i1``."""
        c, major, minor, xdir, t_lo, t_hi = cls._ellipse_span(seg, pts)
        ux, uy = xdir
        vx, vy = -uy, ux
        out = []
        for t in np.linspace(t_lo, t_hi, n):
            ct, st = np.cos(t), np.sin(t)
            out.append((c[0] + major * ct * ux + minor * st * vx,
                        c[1] + major * ct * uy + minor * st * vy))
        # _ellipse_span sorts (t_lo, t_hi), which reverses the sweep when it runs
        # in the decreasing-parameter direction. Order from i0 so that a walk over
        # consecutive segments (contour_points) stays continuous.
        p0 = pts[seg['i0']]
        if (np.hypot(out[0][0] - p0[0], out[0][1] - p0[1])
                > np.hypot(out[-1][0] - p0[0], out[-1][1] - p0[1])):
            out.reverse()
        return out

    def close(self, boundary):
        """Straight segment from the current point back to the start, tagged
        *boundary* (typically the axis). Nothing is added when the contour is
        already back at its start (see :meth:`line_to`)."""
        i0 = len(self._pts) - 1
        if i0 > 0 and self._coincides(self._pts[i0], self._pts[0]):
            return self
        self._segs.append({'kind': 'line', 'i0': i0, 'i1': 0, 'name': boundary})
        return self

    def end_aperture_segments(self, axis_tol=1e-9):
        """Indices ``(left, right)`` of the two beam-aperture segments.

        An aperture is a ``'PMC'`` segment with an endpoint on the axis: every
        model draws its end faces that way (up from ``(z_min, 0)`` at the start
        of the contour, back down to ``(z_max, 0)`` before ``close('AXI')``), so
        this identifies them without relying on segment order. Either element is
        ``None`` when that end has no magnetic aperture — a geometry whose end
        plate is already solid metal, like a closed pillbox.
        """
        found = []
        for idx, s in enumerate(self._segs):
            if s['name'] != 'PMC':
                continue
            r0 = self._pts[s['i0']][1]
            r1 = self._pts[s['i1']][1]
            if min(abs(r0), abs(r1)) <= axis_tol:
                z_mid = 0.5 * (self._pts[s['i0']][0] + self._pts[s['i1']][0])
                found.append((z_mid, idx))
        if not found:
            return None, None
        found.sort()
        left = found[0][1]
        right = found[-1][1]
        if left == right:                       # a single aperture (one open end)
            return (left, None) if len(found) == 1 else (left, right)
        return left, right

    def set_end_conditions(self, left, right):
        """Retag the end apertures so a requested electric wall reaches the mesh.

        Apertures are built as ``'PMC'``, which is the *natural* (magnetic-wall)
        condition — nothing has to be done to honour ``'pmc'``. ``'pec'`` is a
        Dirichlet condition, and the solver selects Dirichlet boundaries by name,
        so that end must be retagged ``'PEC'`` or the request is silently
        dropped. Retagging only ever adds to the Dirichlet set, so a default
        all-``'pmc'`` run meshes exactly as before.

        *left* and *right* are ``'pec'``, ``'pmc'`` or ``'open'``; only ``'pec'``
        retags. Ends that are already solid metal have no ``'PMC'`` aperture to
        retag and are left alone: they satisfy ``'pec'`` as built.
        """
        i_left, i_right = self.end_aperture_segments()
        for idx, want in ((i_left, left), (i_right, right)):
            if idx is not None and str(want).lower() == 'pec':
                self._segs[idx]['name'] = 'PEC'
        return self

    # -- contour sampling ---------------------------------------------------

    def _arc_points(self, seg, n):
        """Sample a three-point circular arc segment."""
        p0 = np.asarray(self._pts[seg['i0']], dtype=float)
        p1 = np.asarray(self._pts[seg['i1']], dtype=float)
        pm = np.asarray(seg['mid'], dtype=float)

        d = 2 * (p0[0] * (pm[1] - p1[1]) + pm[0] * (p1[1] - p0[1]) + p1[0] * (p0[1] - pm[1]))
        if abs(d) < 1e-18:                       # collinear -> straight
            return [tuple(p0), tuple(p1)]
        ux, uy = self._circumcentre(p0, pm, p1)
        centre = np.array([ux, uy])
        radius = np.linalg.norm(p0 - centre)

        a0 = np.arctan2(p0[1] - uy, p0[0] - ux)
        am = np.arctan2(pm[1] - uy, pm[0] - ux)
        a1 = np.arctan2(p1[1] - uy, p1[0] - ux)

        def unwrap(a, ref):
            while a - ref > np.pi:
                a -= 2 * np.pi
            while a - ref < -np.pi:
                a += 2 * np.pi
            return a

        am = unwrap(am, a0)
        a1 = unwrap(a1, am)
        return [(ux + radius * np.cos(t), uy + radius * np.sin(t))
                for t in np.linspace(a0, a1, n)]

    def _segment_length(self, seg):
        """Approximate arclength of a segment, for choosing a sample count."""
        if seg['kind'] == 'line':
            p0 = np.asarray(self._pts[seg['i0']])
            p1 = np.asarray(self._pts[seg['i1']])
            return float(np.linalg.norm(p1 - p0))
        pts = np.asarray(self._segment_points(seg, 33))
        return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

    def _segment_points(self, seg, n):
        """Sample *n* points along one segment, endpoints included."""
        if seg['kind'] == 'line':
            p0 = np.asarray(self._pts[seg['i0']], dtype=float)
            p1 = np.asarray(self._pts[seg['i1']], dtype=float)
            return [tuple(p0 + (p1 - p0) * t) for t in np.linspace(0.0, 1.0, max(2, n))]
        if seg['kind'] == 'arc':
            return self._arc_points(seg, max(3, n))
        if seg['kind'] == 'ellipse':
            return self._ellipse_points(seg, self._pts, n=max(3, n))
        if seg['kind'] == 'spline':
            return self._spline_points(seg, self._pts, n=max(3, n))
        raise ValueError(f"unknown segment kind {seg['kind']!r}")

    def contour_points(self, ds, skip=('AXI',)):
        """The meridian wall as an ordered, densified ``[(z, r), ...]`` polyline.

        Curved segments are sampled at roughly *ds* spacing; straight ones keep
        their two endpoints. Segments whose boundary name is in *skip* are left
        out — by default the axis, since external wake codes want the wall only.

        This is the geometry seam for wakefield solvers: a solver takes the
        contour, not a ``.geo`` file. (The old ABCI writer regex-parsed the
        ``.geo`` text and understood only ``Point`` and ``Ellipse``, so it could
        not see a spline wall and had no source at all for a cavity with no
        ``.geo``.)
        """
        if ds <= 0:
            raise ValueError('ds must be positive')
        out = []
        for seg in self._segs:
            if seg['name'] in skip:
                continue
            if seg['kind'] == 'line':
                n = 2
            else:
                n = int(np.ceil(self._segment_length(seg) / ds)) + 1
                n = max(3, min(n, 2000))
            pts = self._segment_points(seg, n)
            if out and np.allclose(out[-1], pts[0], atol=1e-12):
                pts = pts[1:]
            out.extend(tuple(map(float, p)) for p in pts)
        return out

    def write_geo(self, path, parameters=None, lc=0.005):
        """Write the contour as a gmsh ``.geo`` script, segment for segment.

        Lines stay lines, circular and elliptical arcs become exact ``Circle`` and
        ``Ellipse`` arcs, and a spline keeps its poles as a ``BSpline`` or
        ``Bezier``, so the file describes the wall the solver meshes. Each boundary
        name becomes a ``Physical Line`` group and the enclosed face
        ``Physical Surface("Domain")``. Material regions are not written: a
        ``.geo`` carries the outer contour only. Coordinates are in metres.

        Parameters
        ----------
        path : str
            The ``.geo`` file to write.
        parameters : dict, optional
            Listed in a comment at the top of the file, ``// name = value``. They
            are a record of what built the contour, not gmsh parameters: the
            entities below do not refer to them, and gmsh reserves some names a
            model uses (an ``RFGun`` has a ``T2``). Only scalar entries are listed.
        lc : float
            Characteristic mesh length at every point [m].

        Returns
        -------
        str
            *path*.
        """
        out = [f'// {self.name}: written by cavsim2d from its meridian profile [m]']
        scalars = {k: float(v) for k, v in (parameters or {}).items()
                   if isinstance(v, (int, float, np.integer, np.floating))
                   and not isinstance(v, bool)}
        if scalars:
            out.append('// parameters:')
            out += [f'//   {k} = {v!r}' for k, v in scalars.items()]
        out += ['', 'SetFactory("OpenCASCADE");', '']

        points = [f'Point({i}) = {{{z!r}, {r!r}, 0, {lc}}};'
                  for i, (z, r) in enumerate(self._pts, start=1)]

        def point(z, r):
            points.append(f'Point({len(points) + 1}) = {{{float(z)!r}, {float(r)!r}, 0, {lc}}};')
            return len(points)

        curves, groups = [], {}

        def curve(kind, ids, name):
            curves.append(f'{kind}({len(curves) + 1}) = {{{", ".join(map(str, ids))}}};')
            groups.setdefault(name, []).append(len(curves))

        for seg in self._segs:
            a, b, name = seg['i0'] + 1, seg['i1'] + 1, seg['name']
            kind = seg['kind']
            if kind == 'line':
                curve('Line', (a, b), name)
            elif kind == 'arc':
                # A gmsh Circle takes the short way from start to end, so the
                # three-point arc is written as two halves meeting at its midpoint:
                # each is under pi even when the whole arc is not.
                arc = self._arc_points(seg, 3)
                if len(arc) == 2:                        # collinear: a straight line
                    curve('Line', (a, b), name)
                    continue
                p0, pm, p1 = (np.asarray(p, float) for p in arc)
                centre = self._circumcentre(p0, pm, p1)
                ic, im = point(*centre), point(*pm)
                curve('Circle', (a, ic, im), name)
                curve('Circle', (im, ic, b), name)
            elif kind == 'ellipse':
                c = seg['center']
                major, _, (ux, uy) = self._ellipse_frame(seg['semi_z'], seg['semi_r'])
                ic, imaj = point(*c), point(c[0] + major * ux, c[1] + major * uy)
                curve('Ellipse', (a, ic, imaj, b), name)
            elif kind == 'spline':
                poles = [a] + [point(z, r) for z, r in seg['interior']] + [b]
                curve('Bezier' if seg['spline_kind'] == 'bezier' else 'BSpline', poles, name)
            else:
                raise ValueError(f"unknown segment kind {kind!r}")

        out += points + [''] + curves + ['']
        for name, ids in groups.items():
            out.append(f'Physical Line("{name}") = {{{", ".join(map(str, ids))}}};')
        out += ['', f'Curve Loop(1) = {{{", ".join(map(str, range(1, len(curves) + 1)))}}};',
                'Plane Surface(1) = {1};']
        if self._signed_area() < 0:                      # clockwise: flip the normal
            out.append('Reverse Surface {1};')
        out.append(f'Physical Surface("{self.default_material}") = {{1}};')
        with open(path, 'w') as f:
            f.write('\n'.join(out) + '\n')
        return path

    @staticmethod
    def _circumcentre(p0, p1, p2):
        """Centre of the circle through three (z, r) points."""
        (ax, ay), (bx, by), (cx, cy) = p0, p1, p2
        d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        ux = ((ax ** 2 + ay ** 2) * (by - cy) + (bx ** 2 + by ** 2) * (cy - ay)
              + (cx ** 2 + cy ** 2) * (ay - by)) / d
        uy = ((ax ** 2 + ay ** 2) * (cx - bx) + (bx ** 2 + by ** 2) * (ax - cx)
              + (cx ** 2 + cy ** 2) * (bx - ax)) / d
        return float(ux), float(uy)

    # -- queries ------------------------------------------------------------

    @property
    def points(self):
        """Ordered boundary points [(z, r), ...] (open — start not repeated)."""
        return list(self._pts)

    def _seg_midpoint(self, seg):
        p0 = self._pts[seg['i0']]
        p1 = self._pts[seg['i1']]
        if seg['kind'] == 'arc':
            return seg['mid']
        if seg['kind'] == 'ellipse':
            pts = self._ellipse_points(seg, self._pts, n=3)
            return pts[1]
        if seg['kind'] == 'spline':
            pts = self._spline_points(seg, self._pts, n=3)
            return pts[1]
        return ((p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0)

    def boundary_names(self):
        """Every boundary name the meshed profile will carry — the contour tags
        plus one ``IF_<material>`` interface per material region."""
        return sorted({s['name'] for s in self._segs} | set(self.interface_names()))

    # -- material regions ---------------------------------------------------

    def add_region(self, material, *, z=None, r=None, points=None,
                   color=(1.0, 1.0, 0.0)):
        """Add a material sub-domain: a rectangular ring, or an arbitrary polygon.

        ``material`` names the sub-domain — it becomes the mesh material name the
        solver looks up the permittivity by. ``z=(z0, z1)`` and ``r=(r0, r1)`` are
        its extent in **metres**, clipped to the profile, so a generous span is
        fine::

            p.add_region('ceramic', z=(0.10, 0.15), r=(0.0, 0.10))

        ``points=[(z, r), ...]`` is an arbitrary closed polygon instead, revolved
        into a solid of revolution — a triangle becomes a cone::

            p.add_region('absorber',
                         points=[(0.30, 0.0), (0.42, 0.039), (0.30, 0.039)])

        ``color`` is the region's ``(r, g, b)`` face colour (default yellow),
        carried onto the meshed face so the region is visible when the geometry or
        mesh is drawn (e.g. ``ngsolve.Draw``); it does not affect the solve.

        Regions are cut **in order**: each is clipped against what earlier
        regions have already claimed, so where two overlap the one added first
        wins. A region left with nothing at all — fully outside the profile, or
        fully swallowed by an earlier one — raises.
        """
        if material == self.default_material:
            raise ValueError(
                f"region name {material!r} is the background material name; pick "
                "another name for the region, or change Profile.default_material.")
        if any(reg.material == material for reg in self._regions):
            raise ValueError(f"a region named {material!r} was already added to "
                             f"profile {self.name!r}.")
        self._regions.append(MaterialRegion(material, z, r, color=color,
                                            points=points))
        return self

    def regions(self):
        """The material regions, in the order they were added."""
        return list(self._regions)

    def materials(self):
        """Every material name the meshed profile will carry, background first."""
        return [self.default_material] + [reg.material for reg in self._regions]

    def interface_names(self):
        """The boundary name given to each region's internal interface."""
        return [f'IF_{reg.material}' for reg in self._regions]

    # -- netgen.occ backend -------------------------------------------------

    def to_occ_face(self):
        """Build a netgen.occ Face from the profile segments (lines / arcs).

        Boundary names are *not* set here: OCCGeometry's shape-healing rebuilds
        edges (and strips names) whenever the profile has collinear adjacent
        segments with different tags — e.g. a pillbox end plane, whose beam
        aperture and metal plate are collinear but PMC vs PEC. Instead the
        boundaries are named on the generated mesh (:meth:`_name_boundaries`),
        which is robust to that healing. (Per-edge ``maxh`` hints are stripped by
        the same healing, so local refinement is done with ``RestrictH`` size
        points in :meth:`mesh`, not on the OCC edges.)
        """
        # Deferred: netgen is an optional heavy dependency. Keep `cavsim2d`
        # importable (and Profile constructible) on installs without it.
        from netgen.occ import (Segment, Wire, Face, Pnt, ArcOfCircle,
                                Ellipse, gp_Ax2d, gp_Pnt2d, gp_Dir2d, BezierCurve)

        if len(self._segs) < 3:
            raise ValueError("A profile needs at least 3 segments to bound a face.")

        edges = []
        for s in self._segs:
            p0 = self._pts[s['i0']]
            p1 = self._pts[s['i1']]
            if s['kind'] == 'arc':
                m = s['mid']
                edges.append(ArcOfCircle(Pnt(p0[0], p0[1], 0),
                                         Pnt(m[0], m[1], 0),
                                         Pnt(p1[0], p1[1], 0)))
            elif s['kind'] == 'ellipse':
                c, major, minor, xdir, t_lo, t_hi = self._ellipse_span(s, self._pts)
                ax = gp_Ax2d(gp_Pnt2d(c[0], c[1]), gp_Dir2d(xdir[0], xdir[1]))
                edges.append(Ellipse(ax, major, minor).Trim(t_lo, t_hi).Edge())
            elif s['kind'] == 'spline':
                poles = self._spline_poles(s, self._pts)
                if s['spline_kind'] == 'bezier':
                    edges.append(BezierCurve([Pnt(z, r, 0) for z, r in poles]))
                else:
                    # exact Bezier decomposition; netgen's BSplineCurve is unclamped
                    for bez in self._bspline_to_bezier(poles, self._spline_degree(s, self._pts)):
                        edges.append(BezierCurve([Pnt(z, r, 0) for z, r in bez]))
            else:
                edges.append(Segment(Pnt(p0[0], p0[1], 0), Pnt(p1[0], p1[1], 0)))
        face = Face(Wire(edges))
        face.name = self.default_material
        return face

    def _signed_area(self):
        """Signed area of the contour polygon: > 0 counter-clockwise, < 0 clockwise.

        Only the *sign* is used (to orient the OCC face), so the straight-line
        polygon through the segment endpoints is accurate enough — no closed
        contour flips sign because of an arc's bulge.
        """
        p = np.asarray(self._pts, dtype=float)
        if len(p) < 3:
            return 0.0
        z, r = p[:, 0], p[:, 1]
        return 0.5 * float(np.sum(z * np.roll(r, -1) - np.roll(z, -1) * r))

    def _assert_conformal(self, mesh):
        """Raise if the meshed regions are not conformally joined.

        A non-conformal interface carries two coincident nodes, so the HCurl space
        gets independent DOFs on each side, tangential E is free to jump, and the
        sub-domains stop being electrically connected. The solve still succeeds —
        it just returns modes of the disconnected pieces. That is a silent,
        physically plausible wrong answer, so it is checked rather than trusted.
        """
        pts = np.array([mesh[v].point for v in mesh.vertices], dtype=float)
        if not len(pts):
            return
        _, counts = np.unique(np.round(pts, 12), axis=0, return_counts=True)
        n_dup = int((counts > 1).sum())
        if n_dup:
            raise RuntimeError(
                f"profile {self.name!r}: the material regions "
                f"{[r.material for r in self._regions]} did not mesh conformally — "
                f"{n_dup} interface node(s) are duplicated, so the sub-domains are "
                "electrically disconnected and the eigenmode solve would return "
                "spurious modes of the isolated pieces. This usually means OCC could "
                "not identify the shared edges when gluing; check that the region "
                "bounds do not almost-but-not-quite coincide with a contour segment.")

    def to_occ_shape(self):
        """The meshable netgen.occ shape: the profile face, split into one named
        face per material region plus the background.

        With no regions this is exactly :meth:`to_occ_face` — one face named
        ``default_material`` — so the vacuum path is unchanged.

        With regions, each is intersected with what is left of the profile, named
        after its material, and the remainder keeps ``default_material``. The
        pieces are ``Glue``-d so netgen meshes them **conformally**: the interface
        carries one set of nodes, which is what makes the HCurl space enforce
        tangential-E continuity across it (the physical dielectric interface
        condition) with no special treatment in the solver.
        """
        # Deferred: netgen is an optional heavy dependency.
        from netgen.occ import Glue

        face = self.to_occ_face()
        if not self._regions:
            return face

        # Orientation matters, and silently. A face built from a CLOCKWISE wire
        # produces boolean results whose shared edges ``Glue`` cannot identify:
        # the mesh then carries two coincident nodes on every interface, the
        # sub-domains are electrically disconnected, and the solve returns
        # plausible-looking spurious modes (an isolated sub-domain resonating
        # against its own natural-BC walls). Profiles are conventionally traced
        # clockwise — up the end plane, along the wall, back along the axis — so
        # this flip is the normal case, not the exception. Only done when there
        # are regions to glue, so the single-domain path is untouched.
        if self._signed_area() < 0:
            face = face.Reversed()
            face.name = self.default_material

        rest, pieces = face, []
        for reg in self._regions:
            rface = reg.to_occ_face()
            piece = rest * rface                       # clip to what is still free
            if not len(piece.faces):
                zs = [p[0] for p in self.points]
                rs = [p[1] for p in self.points]
                raise ValueError(
                    f"material region {reg.material!r} (z={reg.z}, r={reg.r}) does not "
                    f"overlap profile {self.name!r}, which spans "
                    f"z={min(zs):.6g}..{max(zs):.6g}, r={min(rs):.6g}..{max(rs):.6g} "
                    f"(metres). Check the units, and that the region is not already "
                    f"fully covered by an earlier one. If it was positioned for a "
                    f"LONGER beam pipe, this profile was built without one: pass the "
                    f"same beampipe_length to profile()/show_geometry() that "
                    f"eigenmode_config['beampipe_length'] sets.")
            piece.name = reg.material
            # Colour the region's faces (default yellow) so a dielectric is visible
            # when the geometry/mesh is drawn (e.g. ngsolve Draw). Cosmetic only —
            # the solve reads the material name, not the colour — so never let a
            # colour-assignment quirk in some netgen build break meshing.
            try:
                piece.faces.col = reg.color
            except Exception:
                pass
            pieces.append(piece)
            rest = rest - rface
        if len(rest.faces):
            rest.name = self.default_material
            pieces.append(rest)
        return Glue(pieces)

    @staticmethod
    def _point_segment_distance(q, p0, p1):
        qx, qy = q
        ax, ay = p0
        bx, by = p1
        abx, aby = bx - ax, by - ay
        denom = abx * abx + aby * aby
        t = 0.0 if denom == 0 else ((qx - ax) * abx + (qy - ay) * aby) / denom
        t = max(0.0, min(1.0, t))
        return np.hypot(qx - (ax + t * abx), qy - (ay + t * aby))

    def _seg_distance(self, q, s):
        """Distance from point *q* to segment *s* (exact for lines; arcs and
        ellipse arcs are sampled into a fine polyline)."""
        p0, p1 = self._pts[s['i0']], self._pts[s['i1']]
        if s['kind'] == 'line':
            return self._point_segment_distance(q, p0, p1)
        if s['kind'] == 'arc':
            m = s['mid']
            return min(self._point_segment_distance(q, p0, m),
                       self._point_segment_distance(q, m, p1))
        if s['kind'] == 'spline':
            pts = self._spline_points(s, self._pts, n=64)
        else:
            pts = self._ellipse_points(s, self._pts, n=32)
        return min(self._point_segment_distance(q, pts[i], pts[i + 1])
                   for i in range(len(pts) - 1))

    def _nearest_segment(self, q):
        """``(name, distance)`` of the profile segment nearest to point *q*."""
        best_name, best_d = None, float('inf')
        for s in self._segs:
            d = self._seg_distance(q, s)
            if d < best_d:
                best_d, best_name = d, s['name']
        return best_name, best_d

    def _segment_of(self, q):
        """Name of the profile segment that point *q* lies on (nearest)."""
        return self._nearest_segment(q)[0]

    def _boundary_name_at(self, q):
        """Boundary name for a mesh boundary element represented by point *q*.

        With material regions the mesh carries interior interface edges as extra
        boundary regions. Naming those by nearest *contour* segment — what the
        single-domain code did — would tag an interface ``'PEC'``, the solver
        would apply a Dirichlet condition on it, and the answer would be silently
        wrong. So compare the two distances directly: whichever of the outer
        contour and the region outlines is nearer wins.

        This needs no tolerance and stays correct where a region *touches* the
        wall: there the region edge coincides with the contour, both distances are
        ~0, and the tie goes to the contour — which is right, because that edge
        really is the cavity wall.
        """
        name, d_outer = self._nearest_segment(q)
        best_if, d_region = None, float('inf')
        for reg in self._regions:
            d = reg.boundary_distance(q)
            if d < d_region:
                d_region, best_if = d, f'IF_{reg.material}'
        return name if d_outer <= d_region else best_if

    def _name_boundaries(self, mesh):
        """Assign boundary names on *mesh* by matching each boundary region to
        the profile segment its elements lie on (works regardless of whether
        OCC preserved the edge names). Interior material interfaces are named
        ``IF_<material>`` — see :meth:`_boundary_name_at`."""
        # Deferred: ngsolve is an optional heavy dependency.
        from ngsolve import BND
        index_name = {}
        for el in mesh.Elements(BND):
            idx = el.index
            if idx in index_name:
                continue
            vs = [mesh[v].point for v in el.vertices]
            q = (sum(p[0] for p in vs) / len(vs), sum(p[1] for p in vs) / len(vs))
            index_name[idx] = self._boundary_name_at(q)
        for idx, name in index_name.items():
            mesh.ngmesh.SetBCName(idx, name)

    @classmethod
    def _spline_speed(cls, seg, pts, u):
        """|dC/du| of a spline segment at parameters ``u``."""
        poles = np.asarray(cls._spline_poles(seg, pts), dtype=float)
        if seg['spline_kind'] == 'bezier':
            m = len(poles) - 1
            dpoles = m * np.diff(poles, axis=0)          # derivative is a degree m-1 Bezier
            k = np.arange(m)
            basis = comb(m - 1, k)[None, :] * (u[:, None] ** k[None, :]) \
                * ((1 - u)[:, None] ** (m - 1 - k)[None, :])
            d = basis @ dpoles
        else:
            deg = cls._spline_degree(seg, pts)
            knots = cls._clamped_uniform_knots(len(poles), deg)
            d = BSpline(knots, poles, deg).derivative()(u)
        return np.linalg.norm(d, axis=1)

    def _stationary_corners(self, rtol=1e-6):
        """Contour points where the tangent vanishes (``|dC/du| = 0``).

        Only spline segments can have these: a control polygon that reverses on
        itself — e.g. the iris of a multicell B-spline built by repeating the
        polygon — gives a vanishing tangent exactly at a knot. netgen's high-order
        curving fails on small elements there.
        """
        corners = []
        for s in self._segs:
            if s['kind'] != 'spline':
                continue
            u = np.linspace(0.0, 1.0, 1025)
            speed = self._spline_speed(s, self._pts, u)
            scale = speed.max()
            if scale <= 0:
                continue
            interior = np.flatnonzero(speed[1:-1] < rtol * scale) + 1
            pts = np.asarray(self._spline_points(s, self._pts, n=1025))
            for i in interior:
                p = tuple(pts[i])
                if not any(np.hypot(p[0] - c[0], p[1] - c[1]) < 1e-9 for c in corners):
                    corners.append(p)
        return corners

    def _region_size_points(self, mp, region_maxh):
        """Add ``RestrictH`` size points over each named region's area.

        A thin region — the 0.5 mm wall of a dielectric tube in a cavity meshed at
        ``h = 20 mm`` — would otherwise be crossed by a single element, or fail to
        mesh at all. Sizing is applied over the region's *area* (not just its
        outline) so the shell is resolved through its thickness.
        """
        by_name = {reg.material: reg for reg in self._regions}
        for name, h in region_maxh.items():
            reg = by_name.get(name)
            if reg is None:
                raise ValueError(
                    f"region_maxh: no material region named {name!r} in profile "
                    f"{self.name!r} (has {sorted(by_name)}).")
            h = float(h)
            if h <= 0:
                raise ValueError(f"region_maxh[{name!r}] must be positive, got {h!r}.")
            nz = max(2, int(np.ceil((reg.z[1] - reg.z[0]) / h)) + 1)
            nr = max(2, int(np.ceil((reg.r[1] - reg.r[0]) / h)) + 1)
            for zv in np.linspace(reg.z[0], reg.z[1], nz):
                for rv in np.linspace(reg.r[0], reg.r[1], nr):
                    # The grid spans the bounding box, so a polygon has to reject
                    # its outside or the sizing leaks into the surrounding vacuum.
                    if reg.contains(float(zv), float(rv)):
                        mp.RestrictH(x=float(zv), y=float(rv), z=0, h=h)

    def mesh(self, maxh, order=1, edge_maxh=None, region_maxh=None):
        """Return a boundary-tagged NGSolve mesh of the profile.

        ``edge_maxh`` (boundary name -> local maxh, metres) refines specific
        boundaries below the global ``maxh`` — e.g. ``{'PEC': 1e-3}`` resolves
        the near-wall field for multipacting while the interior stays coarse.
        Implemented with ``RestrictH`` mesh-size points sampled along the named
        boundary at its target size (per-edge OCC ``maxh`` hints do not survive
        the shape-healing that :meth:`to_occ_face` relies on). Material interfaces
        are addressable here as ``IF_<material>``.

        ``region_maxh`` (material name -> local maxh, metres) does the same over a
        material region's **area**, which is what a thin dielectric shell needs.
        """
        # Deferred: netgen/ngsolve are optional heavy dependencies.
        from netgen.occ import OCCGeometry
        from ngsolve import Mesh
        from netgen.meshing import MeshingParameters

        geo = OCCGeometry(self.to_occ_shape(), dim=2)
        if edge_maxh or region_maxh:
            all_names = {s['name'] for s in self._segs} | set(self.interface_names())
            mp = MeshingParameters(maxh=maxh)
            if region_maxh:
                self._region_size_points(mp, region_maxh)
            for name, h in (edge_maxh or {}).items():
                if name not in all_names:
                    raise ValueError(f"edge_maxh: no boundary named {name!r} in this "
                                     f"profile (has {sorted(all_names)}).")
                if name.startswith('IF_'):
                    # A material interface is not on the contour, so take its
                    # outline straight from the region.
                    reg = next(r for r in self._regions if f'IF_{r.material}' == name)
                    corners = [a for a, _ in reg.edges()] + [reg.edges()[0][0]]
                    pts = np.asarray(corners, dtype=float)
                else:
                    skip = tuple(all_names - {name})
                    # contour_points densifies curved segments at ~h but keeps only
                    # the two endpoints of straight ones, so a flat/tangent wall
                    # section would get no interior size points and stay coarse.
                    # Subdivide every polyline gap wider than h so the refinement
                    # is uniform along the whole boundary.
                    pts = np.asarray(self.contour_points(float(h), skip=skip), dtype=float)
                dense = [pts[0]]
                for a, b in zip(pts[:-1], pts[1:]):
                    d = float(np.hypot(*(b - a)))
                    n_sub = max(1, int(np.ceil(d / float(h))))
                    for k in range(1, n_sub + 1):
                        dense.append(a + (b - a) * (k / n_sub))
                for z, r in dense:
                    mp.RestrictH(x=float(z), y=float(r), z=0, h=float(h))
            mesh = Mesh(geo.GenerateMesh(mp=mp))
        else:
            mesh = Mesh(geo.GenerateMesh(maxh=maxh))
        if self._regions:
            self._assert_conformal(mesh)
        self._name_boundaries(mesh)
        if order and order > 1:
            try:
                mesh.Curve(order)
            except Exception as exc:
                corners = self._stationary_corners()
                if not corners:
                    raise
                where = ', '.join('(%.6g, %.6g)' % c for c in corners[:3])
                raise RuntimeError(
                    f"netgen could not build the order-{order} curved mesh at maxh={maxh:g} "
                    f"for profile {self.name!r}.\n"
                    f"The contour has {len(corners)} stationary corner(s) - points where the "
                    f"spline's tangent vanishes — near {where}.\n"
                    "This happens when a control polygon reverses on itself, e.g. the iris of a "
                    "multicell B-spline built by repeating the polygon. The corner is real "
                    "geometry (gmsh only survives it by rounding it off), but netgen's high-order "
                    "curving fails on small elements there.\n"
                    "Workarounds: use kind='Bezier' (one curve per cell, no stationary corner), "
                    "coarsen maxh, or lower the mesh order."
                ) from exc
        return mesh


def mesh_from_profile(profile, maxh, order=1):
    """Convenience wrapper: mesh a :class:`Profile`."""
    return profile.mesh(maxh=maxh, order=order)
