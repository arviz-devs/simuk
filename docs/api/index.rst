API Reference
=============

This reference provides detailed documentation for user functions in the current release of Simuk.

Simulation based calibration
----------------------------

.. currentmodule:: simuk

.. autosummary::
   :toctree: generated/

    SBC

Plotting
--------

The plotting functions use the current ArviZ style. To use the style shown in the
examples, call ``arviz_plots.style.use("arviz-variat")`` before plotting.

.. autosummary::
   :toctree: generated/

    plot_ecdf
    plot_parameter_recovery
