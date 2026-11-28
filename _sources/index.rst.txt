cavsim2d
========

cavsim2d designs and analyses axisymmetric RF cavities, such as the elliptical
superconducting cavities of particle accelerators, in Python. Describe a cavity by a
handful of dimensions, and cavsim2d finds its resonant modes and their figures of
merit, tunes it to a frequency, computes the wake a passing bunch leaves, checks it
for multipacting, optimises its shape, and quantifies how manufacturing tolerances
spread the results.

Where to start
--------------

- New to cavsim2d? :doc:`installation`, then the :doc:`quickstart`, then the
  :doc:`tutorials <tutorials/index>` in order.
- Looking for how to do one thing? The user guide has a page for each analysis, each
  ending with how-to guides for specific tasks.
- Need a setting or a function? The :doc:`configuration` reference lists every
  setting, and the :doc:`api` every class and method. The :doc:`glossary` defines the
  terms.

.. toctree::
   :maxdepth: 1
   :caption: Getting started

   introduction
   installation
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   tutorials/index

.. toctree::
   :maxdepth: 1
   :caption: User guide

   concepts
   geometry
   beamlines
   eigenmode
   tuning
   wakefield
   frequency_domain
   multipacting
   optimisation
   uq
   extending

.. toctree::
   :maxdepth: 1
   :caption: Background

   background/index
   theory

.. toctree::
   :maxdepth: 1
   :caption: Validation

   validation/index

.. toctree::
   :maxdepth: 1
   :caption: Reference

   configuration
   api
   glossary
   references

Indices
-------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
