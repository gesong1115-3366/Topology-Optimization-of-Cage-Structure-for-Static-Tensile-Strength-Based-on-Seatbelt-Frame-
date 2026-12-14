# 3D Seatbelt Frame Topology Optimization

A Python research prototype for **three-dimensional topology optimization of a seatbelt retractor cage frame under static tensile loading**. The program combines hexahedral finite element analysis (FEA), SIMP density interpolation, optimality-criteria (OC) updates, a geometric multigrid-preconditioned conjugate-gradient solver, interactive visualization, and STL mesh export.

> **Status:** Research / demonstration code. Numerical accuracy, solver convergence, strength predictions, and STL manufacturability have not been independently validated. Do not use the output as a safety-critical design approval.

## Features

- 3D linear-elastic FEA using eight-node hexahedral (H8) elements.
- Multi-resolution topology optimization with SIMP penalization and OC density updates.
- Four-level geometric multigrid infrastructure and preconditioned conjugate-gradient linear solves.
- Configurable cage envelope, spool opening, mounting bolt, anti-rotation pin holes, and tensile loading direction.
- Preset material properties, including S550MC, S600MC, S500MC, 42CrMo4, 17-4PH, Ti-6Al-4V, and an aluminum-alloy entry.
- Tkinter parameter dialog and Matplotlib visualization of density evolution, compliance history, and approximate von Mises stress.
- Smoothed surface reconstruction and binary STL export in millimeters.

## Installation

Requires Python 3.10+ (recommended) and a desktop environment capable of displaying Tkinter and Matplotlib windows.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate
python -m pip install -r requirements.txt
```

Tkinter is provided with many Python distributions, but is **not** installed through `requirements.txt`. On Linux, you may need to install your distribution's `python3-tk` package separately.

## Run

Save the original script in the repository root as `seatbelt_frame_topology_optimization.py`, then run:

```bash
python seatbelt_frame_topology_optimization.py
```

1. Select a preset or enter the cage geometry, mounting holes, material, load, and volume fraction.
2. Click **Start Optimization & Bionic Mesh**.
3. Monitor the optimization and convergence plots.
4. Inspect the final 3D view and export the STL using the on-screen button.

**Resource warning:** The default configuration requests high-resolution 3D FEA and very dense surface reconstruction. It may require substantial RAM and runtime. Test and profile on an appropriate workstation before attempting full-resolution runs.

## Default example configuration

| Parameter | Default |
| --- | --- |
| Envelope (X × Y × Z) | 72 × 58 × 114 mm |
| Spool hole diameter | 40 mm |
| Mounting bolt clearance diameter | 10.5 mm (M10 preset) |
| Tensile load | 18 kN in +Z |
| Material | S550MC (preset properties) |
| Initial target volume fraction | 0.15 |
| Target yield safety factor setting | 1.60 |
| SIMP penalty | 3.0 |

These values are **software defaults**, not validated requirements or design allowables.

## Method overview

The density-based formulation uses SIMP-type elastic stiffness interpolation:

\[
E_e(\rho_e) = E_0\left[E_{\min,\mathrm{ratio}} + (1-E_{\min,\mathrm{ratio}})\rho_e^p\right]
\]

The code computes compliance from the main load case, uses a secondary load case and stress-weighted sensitivity heuristics during updates, and adjusts the volume target using estimated stress metrics. This is **not** a rigorously formulated stress-constrained optimization algorithm.

### Important interpretation notes

- The displayed stress metric uses a high percentile of a density-relaxed, element-center von Mises estimate, **not** the absolute peak stress of a verified solid CAD geometry.
- Reported yield/ultimate safety-factor ratios are screening indicators only; they do not establish tensile strength, failure load, or regulatory compliance.
- The code currently does not enforce a successful convergence status from every conjugate-gradient solve.
- Mesh smoothness, watertightness, hole tolerances, and printability of exported STL files require independent checks.
- Reanalyze any reconstructed design using a separate, appropriately converged FEA model and representative boundary conditions before considering physical testing.

## Dependencies

See [`requirements.txt`](requirements.txt) for third-party Python packages. `os`, `struct`, `sys`, and `tkinter` are Python standard-library modules (Tkinter availability depends on the Python installation).

## Repository layout

```text
.
├── README.md
├── requirements.txt
└── seatbelt_frame_topology_optimization.py
```

## Data and confidentiality

This project is inspired by a seatbelt retractor frame concept. Before publishing, ensure all geometry, load cases, material data, screenshots, and code are authorized for public release. Replace proprietary inputs with generic demonstration cases where necessary.

## License

No license has been selected yet. Add a `LICENSE` file only after confirming code ownership and the intended open-source terms. Without a license, reuse rights are not automatically granted.

## Author

Song Ge
