API Reference
=============

The public API is what ``from cavsim2d import ...`` exposes: the study container,
the cavity models, and the analysis solver namespaces. Internal modules are
documented in their own docstrings but are not part of the supported surface.

Study
-----

.. autoclass:: cavsim2d.study.Study
   :members:
   :inherited-members:
   :undoc-members:
   :show-inheritance:

Cavity models
-------------

All models inherit the run / tune / plot machinery from :class:`Cavity` and add
their own geometry parameterisation and tuning handles.

.. autoclass:: cavsim2d.models.base.Cavity
   :members:
   :inherited-members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: cavsim2d.models.elliptical.EllipticalCavity
   :members:
   :show-inheritance:

.. autoclass:: cavsim2d.models.elliptical_flattop.EllipticalCavityFlatTop
   :members:
   :show-inheritance:

.. autoclass:: cavsim2d.models.pillbox.Pillbox
   :members:
   :show-inheritance:

.. autoclass:: cavsim2d.models.rfgun.RFGun
   :members:
   :show-inheritance:

.. autoclass:: cavsim2d.models.spline.SplineCavity
   :members:
   :show-inheritance:

Beam-line elements
------------------

Devices that concatenate into a beam line with ``+``. See
:ref:`geometry-assembly`.

.. autoclass:: cavsim2d.models.beampipe.Beampipe
   :members:
   :show-inheritance:

.. autoclass:: cavsim2d.models.bellows.Bellows
   :members:
   :show-inheritance:

.. autoclass:: cavsim2d.models.taper.Taper
   :members:
   :show-inheritance:

.. autoclass:: cavsim2d.models.bla.BLA
   :members:
   :show-inheritance:

.. autoclass:: cavsim2d.models.assembly.Assembly
   :members:
   :show-inheritance:

Analysis namespaces
-------------------

Reached as ``cav.eigenmode``, ``cav.wakefield``, ``cav.fds``, ``cav.tune``,
``cav.multipacting`` and ``study.optimisation``.

.. autoclass:: cavsim2d.solvers.solver_objects.EigenmodeSolver
   :members:
   :inherited-members:
   :show-inheritance:

.. autoclass:: cavsim2d.solvers.solver_objects.WakefieldSolver
   :members:
   :inherited-members:
   :show-inheritance:

.. autoclass:: cavsim2d.solvers.fds_solver.FrequencyDomainSolver
   :members:
   :inherited-members:
   :show-inheritance:

.. autoclass:: cavsim2d.solvers.solver_objects.TuneSolver
   :members:
   :inherited-members:
   :show-inheritance:

.. autoclass:: cavsim2d.solvers.solver_objects.MultipactingSolver
   :members:
   :inherited-members:
   :show-inheritance:

.. autoclass:: cavsim2d.solvers.solver_objects.OptimisationSolver
   :members:
   :inherited-members:
   :show-inheritance:

Result objects
--------------

.. autoclass:: cavsim2d.solvers.fds.results.SweepResult
   :members:

.. autoclass:: cavsim2d.solvers.fds.rom.ReducedModel
   :members: solve, eigenmodes, eigenmode_table, loaded_resonances, save, load

.. autoclass:: cavsim2d.solvers.fds.concat.ConcatenatedSystem
   :members: solve, eigenmode_table

.. autoclass:: cavsim2d.solvers.eigenmode_result.EigenmodeResult
   :members:
   :show-inheritance:

Reading results by name
-----------------------

Every result dict (``cav.eigenmode.qois``, ``cav.wakefield.qois``, ...) and the
study tables (``study.summary()``, ``study.results()``) read a quantity by its full
name or a short one. These are the rules.

.. automodule:: cavsim2d.utils.qoi_names
   :members: resolve, find, resolve_many, QOIDict, QOIKeyError, ALIASES, FIGURES_OF_MERIT
