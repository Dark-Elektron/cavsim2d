Glossary
========

The terms the documentation uses, in plain words. Where a term is also the name of a
result, its key is given in brackets.

.. glossary::
   :sorted:

   Accelerating gradient (``Eacc [MV/m]``)
      The accelerating voltage divided by the active length of the cavity: the energy
      a particle gains per metre.

   Accelerating mode
      The mode whose field pushes the beam along the axis, usually the lowest monopole
      mode of a single cell and the :term:`pi-mode` of a multicell cavity.

   Accelerating voltage (``Vacc [MV]``)
      The energy a particle of unit charge gains crossing the cavity along the axis,
      as the field oscillates while it passes.

   Assembly
      A structure joined from several devices with ``+``, such as a beam pipe, a
      bellows, a cavity and an absorber, and analysed as one cavity. See
      :doc:`beamlines`.

   Axisymmetric
      Unchanged by a rotation about the beam axis. cavsim2d analyses axisymmetric
      structures through their outline in the ``(z, r)`` half-plane, which is why it
      is fast.

   Azimuthal order
      How many times a mode's field pattern repeats around the axis, :math:`m`:
      0 for a :term:`monopole mode`, 1 for a :term:`dipole mode`, 2 for a quadrupole
      mode. cavsim2d calls it the :term:`polarisation`.

   Beam pipe
      The straight pipe at each end of a cavity, through which the beam enters and
      leaves.

   Bpk/Eacc (``Bpk/Eacc [mT/MV/m]``)
      The highest magnetic field on the wall over the accelerating gradient. A
      superconducting wall stops superconducting above a critical magnetic field, so
      a lower value allows a higher gradient.

   Cell
      The repeating unit of a multicell cavity, from one :term:`iris` to the next. The
      end cells sit next to the beam pipes; the others are the mid (inner) cells.

   Counter function (``c20/c0``)
      In multipacting, the fraction of the launched electrons still bouncing after 20
      impacts.

   Cutoff frequency
      The lowest frequency at which a field pattern can travel along a pipe. Below it,
      the field dies away along the pipe, so a mode below the cutoff of the beam pipes
      is trapped in the cavity.

   Dipole mode
      A mode of azimuthal order 1. Its field deflects the beam sideways, so dipole
      modes excited by the beam can make it unstable.

   Eigenmode
      A field pattern that oscillates in the cavity on its own, at its own frequency:
      one of the cavity's resonances.

   End cell
      See :term:`cell`.

   Enhanced counter (``e20/c0``)
      In multipacting, the number of electrons after 20 impacts, counting the
      electrons each impact frees, per electron launched. Above 1, their number grows.

   Epk/Eacc (``Epk/Eacc []``)
      The highest electric field on the wall over the accelerating gradient. A high
      surface field pulls electrons out of the wall, so a lower value allows a
      higher gradient.

   Equator
      The widest part of a cell, at its largest radius, ``Req``.

   Field flatness (``ff [%]``)
      The lowest peak of the on-axis accelerating field in any cell over the highest.
      100 % means every cell gives the beam the same push.

   Figure of merit
      A number that rates a cavity design, such as R/Q, G, Epk/Eacc or Bpk/Eacc.
      Results tables call them QOIs, quantities of interest.

   Geometry factor (``G [Ohm]``)
      The quality factor multiplied by the surface resistance of the wall. It depends
      only on the shape of the cavity and the mode, not on the wall material.

   Half-cell
      Half of a cell, from an iris to the equator. Seven dimensions describe an
      elliptical half-cell.

   Higher-order mode
      Any mode other than the accelerating one, abbreviated HOM. A passing beam leaves
      energy in them.

   Impedance
      How strongly the cavity reacts to a beam at each frequency: the
      :term:`wakefield` as a spectrum. Its peaks are the cavity's modes.

   Iris
      The narrowest part of the wall, where the beam passes from one cell to the next,
      at radius ``Ri``.

   kcc (``kcc [%]``)
      The coupling between neighbouring cells: the width of the fundamental
      :term:`passband` relative to its centre frequency.

   Kick factor (``|k_kick| [V/pC/m]``)
      The sideways kick a bunch's wake gives a following particle, per unit charge
      and per metre of offset from the axis.

   Loss factor (``|k_loss| [V/pC]``)
      The energy a bunch leaves in the cavity, per unit charge squared.

   Mesh
      The cavity's cross-section divided into small triangles, the elements, on which
      the fields are computed. ``h`` is the largest element size and ``p`` the
      polynomial order inside each element; a finer mesh gives a more accurate result
      and takes longer.

   Mid cell
      See :term:`cell`.

   Mode of interest
      The mode whose figures of merit ``cav.eigenmode.qois`` reports: by default the
      accelerating mode. ``mode_of_interest`` sets it, counting modes from 1.

   Monopole mode
      A mode of azimuthal order 0, the same all around the axis. The accelerating
      mode is a monopole mode.

   Multipacting
      A growing cloud of electrons at the wall: electrons that the field returns to
      the wall in step with its oscillation free more electrons at each impact. See
      :doc:`multipacting`.

   Operating point
      The beam parameters of one machine setting (energy, current, bunch length, ...),
      used to compute the power a beam leaves in the higher-order modes.

   Pareto front
      The designs that no other design beats in every objective at once. Moving along
      the front trades one objective for another.

   Passband
      The modes of a multicell cavity that come from one mode of a single cell. An
      N-cell cavity has N of them at close frequencies, differing in how the field's
      phase changes from cell to cell.

   PEC
      Perfect electric conductor: the label of the metal wall in a cavity's outline.

   Pi-mode
      The mode of a passband in which the field flips sign from each cell to the next.
      It is the accelerating mode of a multicell cavity.

   PMC
      Perfect magnetic conductor: the label of an opening or a symmetry plane in a
      cavity's outline, such as the open end of a beam pipe.

   PML
      Perfectly matched layer: an absorbing layer at the end of a beam pipe, which
      lets waves travel out of the cavity without reflecting.

   Polarisation
      In cavsim2d, the :term:`azimuthal order` of a mode, by name: ``'monopole'``,
      ``'dipole'``, ``'quadrupole'``, and so on.

   Quality factor (``Q []``)
      How slowly a mode loses its energy: :math:`2\pi` times the stored energy over
      the energy lost in one period. The external Q, ``Q_ext``, counts only the energy
      that leaves through the beam pipes or ports.

   R/Q (``R/Q [Ohm]``)
      How strongly a mode and the beam couple: :math:`V^2/(\omega U)`, the voltage
      squared over the angular frequency times the stored energy. It depends only on
      the shape of the cavity and the mode.

   Secondary emission yield
      The average number of electrons an electron impact frees from the wall, as a
      function of the impact energy, abbreviated SEY.

   Study
      A project folder holding several cavities, which you analyse and compare
      together. See :doc:`concepts`.

   Sweep
      A family of cavities in which one or more dimensions take a range of values.

   Tuning
      Changing a dimension of a cavity until a mode sits at a target frequency. See
      :doc:`tuning`.

   Uncertainty quantification
      Working out how far the figures of merit spread when the dimensions vary within
      their manufacturing tolerances, abbreviated UQ. See :doc:`uq`.

   Wakefield
      The fields a bunch of particles leaves behind as it crosses a cavity. See
      :doc:`wakefield`.
