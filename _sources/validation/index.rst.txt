Validation
==========

How far can you trust the numbers cavsim2d reports? These pages compare its results
with exact answers, with other codes and with each other, and measure how the mesh and
the solver settings change them. You do not need them to use cavsim2d; they are here so
you can check its accuracy for yourself.

Against exact answers
---------------------

- :doc:`../examples/eigenmode/pillbox`: every mode of a closed cylinder, monopole to
  high azimuthal order, against the analytic spectrum.
- :doc:`../examples/convergence/mesh_convergence`: how the error of a frequency falls
  as the mesh is refined, for a cavity whose frequency is known exactly.

Accuracy against time
---------------------

- :doc:`../examples/convergence/solver_settings`: what each eigensolver setting costs
  in time and buys in accuracy, on a fixed mesh.

Against other methods and codes
-------------------------------

- :doc:`../examples/eigenmode/open_boundary_impedance`: the impedance built from the
  modes of an open-ended solve, against the wakefield solver.
- :doc:`../examples/eigenmode/dielectric_loss`: the perturbative dielectric loss
  against the full lossy solve, over a range of loss tangents.
- :doc:`../examples/frequency_domain/eigenmodes_rom_concat`: the resonances of reduced
  and joined frequency-domain models against the eigenmode solver.
- :doc:`../examples/frequency_domain/cavity_impedance_abci`: the impedance spectrum of
  a cavity from the frequency-domain solver against ABCI.
- :doc:`../examples/frequency_domain/beam_impedance_abci`: the beam coupling impedance
  of a collimator from the frequency-domain solver against ABCI.

.. toctree::
   :hidden:

   ../examples/eigenmode/pillbox
   ../examples/convergence/mesh_convergence
   ../examples/convergence/solver_settings
   ../examples/eigenmode/open_boundary_impedance
   ../examples/eigenmode/dielectric_loss
   ../examples/frequency_domain/eigenmodes_rom_concat
   ../examples/frequency_domain/cavity_impedance_abci
   ../examples/frequency_domain/beam_impedance_abci
