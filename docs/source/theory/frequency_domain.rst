Frequency-Domain Analysis
=========================

The frequency-domain solver works on the discretisation of the eigenmode solver
(:doc:`eigenmode`): for azimuthal order :math:`m`, the meridian field
:math:`\mathbf u = (E_z, E_r)` in :math:`H(\mathrm{curl})` of order :math:`p` and the
scaled azimuthal field :math:`v = r E_\phi` in :math:`H^1` of order :math:`p + 1`.
The time dependence is :math:`e^{j\omega t}`.

System matrices
---------------

With the angular integral :math:`a_m = 2\pi/\nu_m` (:math:`\nu_0 = 1`,
:math:`\nu_{m \ge 1} = 2`) the stiffness and mass matrices are those of the
three-dimensional field of one polarisation:

.. math::

   K_{ij} = \frac{a_m}{\mu_0}\int_\Omega \Big[\mathrm{rot}\,\mathbf u_i\,\mathrm{rot}\,\mathbf u_j\,r
      + \frac{(m\mathbf u_i + \nabla v_i)\cdot(m\mathbf u_j + \nabla v_j)}{r}\Big]\,\mathrm{d}r\,\mathrm{d}z,
   \qquad
   (M - jD)_{ij} = a_m\varepsilon_0\int_\Omega \varepsilon_r\Big[\mathbf u_i\cdot\mathbf u_j\,r
      + \frac{v_i v_j}{r}\Big]\,\mathrm{d}r\,\mathrm{d}z,

with the complex permittivity :math:`\varepsilon_r = \varepsilon' - j\varepsilon''`.
Neither depends on frequency, and :math:`\mathbf A(\omega) = \mathbf K - \omega^2(\mathbf M - j\mathbf D)`.

Ports
-----

A port is an open pipe end :math:`z = z_p`, :math:`0 \le r \le b`. Its modes of
order :math:`m` are :math:`\mathrm{TM}_{mn}` (:math:`k_c = j_{mn}/b`) and
:math:`\mathrm{TE}_{mn}` (:math:`k_c = j'_{mn}/b`) with the transverse profiles

.. math::

   \mathbf e^{\mathrm{TM}} = \Big(-k_c J_m'(k_c r),\ \frac{m}{r}J_m(k_c r)\Big),
   \qquad
   \mathbf e^{\mathrm{TE}} = \Big(\frac{m}{r}J_m(k_c r),\ -k_c J_m'(k_c r)\Big)

in :math:`(E_r, E_\phi)`, normalised to :math:`a_m\int_0^b|\mathbf e|^2 r\,\mathrm{d}r = 1`.
A port mode is driven by its modal current, :math:`\mathbf n\times\mathbf H = \sum_n I_n\mathbf e_n`,
a natural boundary condition. The modal voltages :math:`V_n = \int\mathbf E\cdot\mathbf e_n\,\mathrm{d}S`
are :math:`\mathbf V = \mathbf B^T\mathbf x`, with :math:`b_{jn} = a_m\int_0^b(e_r u_{j,r} r + e_\phi v_j)\,\mathrm{d}r`. Then

.. math::

   \mathbf A(\omega)\,\mathbf X = \omega\mathbf B,\qquad
   \mathbf Z = j\,\mathbf B^T\mathbf X,\qquad
   \mathbf Y = \mathbf Z^{-1},\qquad
   \mathbf S = \mathbf Z_\mathrm{ref}^{-1/2}(\mathbf Z - \mathbf Z_\mathrm{ref})(\mathbf Z + \mathbf Z_\mathrm{ref})^{-1}\mathbf Z_\mathrm{ref}^{1/2},

with the wave impedances :math:`Z_\mathrm{TE} = \omega\mu_0/k_z` and
:math:`Z_\mathrm{TM} = k_z/(\omega\varepsilon_0)`,
:math:`k_z = \sqrt{k^2 - k_c^2}` on the branch :math:`\mathrm{Im}\,k_z \le 0`, as
reference (the pseudo-waves of :cite:t:`MarksWilliams1992`). A port mode that is
not driven is open, so the resonances of :math:`\mathbf Z` are those of the
structure with magnetic-wall pipe ends.

The beam
--------

A charge :math:`q` moving at :math:`v = \beta c` along the axis, or its azimuthal
harmonic :math:`m` off the axis, drives the field. Its own field is singular on
the axis for :math:`m = 0`, so the field is split, :math:`\mathbf E = \mathbf E^\mathrm{ref} + \mathbf E^\mathrm{s}`.
The reference field is known in closed form and never put on the mesh. It is the
field of the normalised multipole source of order :math:`m`, with the potential

.. math::

   \hat\psi_m(r) = \frac{\nu_m q}{2\pi\varepsilon_0 v}\,\frac{(\kappa/2)^m}{m!}
      \big[K_m(\kappa r) - C\,I_m(\kappa r)\big],
   \qquad \kappa = \frac{\omega}{\beta\gamma c},

in free space (:math:`C = 0`) or in a pipe of radius :math:`b`
(:math:`C = K_m(\kappa b)/I_m(\kappa b)`), and
:math:`E_r = -\hat\psi_m'`, :math:`E_\phi = m\hat\psi_m/r`,
:math:`E_z = j(\kappa^2/k_b)\hat\psi_m`, :math:`H_\phi = (\beta/Z_0)E_r`,
:math:`H_r = -(\beta/Z_0)E_\phi`, all times :math:`e^{-jk_b z}`. The pipe field is
used when both ports have the same radius; the free-space field otherwise. The
remainder :math:`\mathbf E^\mathrm{s}` has no source inside the beam's vacuum
cylinder and is regular on the axis. It is driven by

- the wall data :math:`\mathbf n\times\mathbf E^\mathrm{s} = -\mathbf n\times\mathbf E^\mathrm{ref}`
  on the walls, which vanish on pipe walls of the reference radius;
- the contrast load :math:`\omega^2(\varepsilon - \varepsilon_0)\mathbf E^\mathrm{ref}` in
  dielectric regions;
- with the free-space reference, the flux of the image field
  :math:`\mathbf E^\mathrm{inc} - \mathbf E^\mathrm{ref}` through each port, where
  :math:`\mathbf E^\mathrm{inc}` is the beam's field in that port's pipe.

Generalised matrices
--------------------

The beam is one more port, with its current :math:`i` and voltage
:math:`v = \int E^\mathrm{s}_z(r_t, z)\,e^{jk_b z}\,\mathrm{d}z/N_m(r_t)`, read on a line
:math:`r = r_t` and divided by :math:`N_m(r) = m!(2/\kappa)^m I_m(\kappa r)`
(:math:`r^m` at :math:`\beta = 1`). The port voltages describe the field beyond
the beam's own pipe field, :math:`\mathbf V = \mathbf B^T\mathbf e^\mathrm{s} - \mathbf r\,i`.
One factorisation of :math:`\mathbf A(\omega)` gives

.. math::

   \begin{bmatrix}\mathbf V\\ v\end{bmatrix} = \tilde{\mathbf Z}\begin{bmatrix}\mathbf I\\ i\end{bmatrix},
   \qquad
   \tilde{\mathbf Z} = \begin{bmatrix}\mathbf Z & \mathbf k_Z\\ \mathbf h_Z & z_{oc}\end{bmatrix},

and with every port mode matched, the CSC-BEAM matrix of :cite:t:`Flisgen2020`,
:math:`\tilde{\mathbf S}_\mathrm{CSC} = (\mathbf S, \mathbf k, \mathbf h, z_b)` with
:math:`z_b = z_{oc} - \mathbf h_Z(\mathbf Z + \mathbf Z_\mathrm{ref})^{-1}\mathbf k_Z`.

The waves leaving through the ports act on the beam beyond the model too. A
:math:`\mathrm{TM}_{mn}` wave leaving port :math:`p` (outward normal :math:`n_z`)
with modal voltage :math:`V` has
:math:`E_z = a J_m(k_c r)e^{-jk_z|z - z_p|}` with :math:`a = -j n_z k_c^2 V/(k_z N)`,
:math:`N` the norm of its profile, and adds

.. math::

   T = \frac{e^{jk_b z_p}\,a\,J_m(k_c r_t)}{j\,(k_z - n_z k_b)\,N_m(r_t)}

to the beam voltage. The denominator never vanishes, since
:math:`\mathrm{Re}\,k_z < k \le k_b`. The beam coupling impedance with matched
ports is

.. math::

   \hat Z_m = -\Big(z_b + \sum_{\text{TM modes}} T\Big),

the longitudinal impedance :math:`Z_\parallel` for :math:`m = 0` and the normalised
dipole impedance for :math:`m = 1`, whose transverse impedance is
:math:`Z_\perp = (v/\omega)\,\hat Z_1`. With the tails, :math:`\hat Z_m` is the
impedance of the structure with infinitely long pipes. For :math:`\beta < 1` and
unequal pipes no such impedance exists; the result then refers to the port planes.

Reduced models
--------------

Solutions at a few frequencies (snapshots) span a basis by proper orthogonal
decomposition :cite:p:`Sirovich1987`. Every snapshot is first split
:math:`\mathbf M`-orthogonally into its part in the null space of the curl, the
fields :math:`(\nabla\eta, -m\eta)`, and the rest, and the two parts are reduced
separately. :math:`\mathbf K` vanishes on the first block, which keeps the
quasi-static part of :math:`\mathbf Z`, and the eigenvalues of the second block
are bounded below by the true resonances, so the reduced model has no spurious
ones. With the basis :math:`\mathbf W` normalised to
:math:`\mathbf W^T\mathbf M\mathbf W = \mathbf 1`,

.. math::

   \big(\hat{\mathbf A} - \omega^2(\mathbf 1 - j\hat{\mathbf D})\big)\,\mathbf y = \omega\hat{\mathbf B},
   \qquad \mathbf Z = j\hat{\mathbf B}^T\mathbf y .

The beam's wall data and loads change shape with frequency. They are interpolated
at Chebyshev points of the band, with the phase :math:`e^{-jk_b z_c}` of the model's
centre taken out, so the reduced model needs no mesh.

Concatenation
-------------

Reduced models of segments that meet at a port plane are joined by continuity of
every modal voltage at the cut, :math:`\mathbf G^T\mathbf y = \mathbf s`, where
:math:`\mathbf s` carries what the beam's own field contributes to the port
voltages of the two faces. The solution is a particular solution plus an element
of the null space of :math:`\mathbf G^T`; the current balance at the cut is the
natural condition of this Galerkin projection
:cite:p:`Flisgen2015`. Each segment's beam column enters with the delay
:math:`e^{-jk_b z_i}` of its position.

Resonances
----------

With every port open the resonances are the eigenvalues of
:math:`\mathbf K\mathbf x = \omega^2\mathbf M\mathbf x` (of :math:`\hat{\mathbf A}`
for a reduced or joined model). With every port mode terminated in its wave
impedance they solve

.. math::

   \big(\hat{\mathbf A} + j\omega\,\hat{\mathbf B}\,\mathbf Z_\mathrm{ref}^{-1}(\omega)\,\hat{\mathbf B}^T - \omega^2\big)\mathbf y = 0,

which is solved by its linearisation with :math:`\mathbf Z_\mathrm{ref}` taken at the
real part of the resonance, until that settles. The loaded quality factor is
:math:`Q_L = \mathrm{Re}\,\omega/(2\,\mathrm{Im}\,\omega)`, and the external Q of
each port follows from the share of the power it takes.
