# Differentiable waveguide optimization

End-to-end gradient-based optimization of a slanted-grating AR waveguide
(in-coupler, folding couplers, out-couplers) over 9 wavelengths, using a
differentiable RCWA model coupled to a differentiable ray tracer.

## Authors and contributions

- **Yefu Zhang** developed the differentiable RCWA model, the differentiable
  ray-tracing model, the optimization framework and the supporting utilities.
- **Yuqiang Ding** developed the waveguide structure generation module
  (`waveguide_structure_gene.py`).

## Files

| File | Contents |
|---|---|
| `main_optimization.py` | Main script: builds the waveguide, sets up the RCWA, LUT and ray-tracing models, and runs the Adam optimization of slant angle, thickness and fill factor for the IC, FC and OC gratings. |
| `diff_RCWA_model.py` | Differentiable RCWA (`SRGPermittivity`, `DifferentiableRCWA1D_Efield`, `SlantedDifferentiableRCWA1D_Efield_CKP`). |
| `waveguide_structure_gene.py` | Waveguide layout generation (`couplers_coor_full_color_customize_AUO_mesh` and the geometry helpers it uses). |
| `diff_raytracing_model.py` | Differentiable ray tracing (`Rays`, `RectWaveguide`, `GratingRegion`, `TopSurfacePartition`, `LUTModel_slant`, `Simulator_nLUT_record`). |
| `helpers.py` | Utilities: ray sampling, eyebox evaluation and CV metrics, sigmoid parameter mapping, plotting, checkpoints. |

## Requirements

Python 3, a CUDA GPU, and: `torch`, `numpy`, `scipy`, `shapely`, `matplotlib`.

## Run

```
cd packaged_code
python main_optimization.py
```

The optimization history is saved every 10 steps to
`slanted_2d_optimization_history_<date>.npz` in the working directory.

## Tips

- **Gradient descent easily gets stuck in a local minimum.** The loss
  (efficiency plus FoV, color and eyebox uniformity) is highly non-convex in
  the grating parameters. With dozens of thicknesses and fill factors there
  are many local minima, so the result depends heavily on the starting point.
- **Recommended: global search first, then gradient descent.**
  1. Run a global search or black-box optimizer (for example CMA-ES, a
     genetic algorithm or Bayesian optimization) to find a good region of the
     design space.
  2. Use its best design as the starting point for this gradient-based
     optimization, which then refines it.
- **Changing the start point:** by default the optimization starts at the
  center of each variable's range (22.5° slant, 405 nm thickness, 0.5 fill
  factor). To start from a global-search result, replace the
  `slant_*`, `thick_*` and `ff_*` starting values in `main_optimization.py`
  with that design. Keep the same array lengths: one thickness and fill
  factor per folding coupler (`num_FC`) and per out-coupler (`num_OC`).
- **Stay inside the ranges:** the variables are mapped through a sigmoid onto
  their ranges (`a_min`/`a_max`, `t_min`/`t_max`, `ff_min`/`ff_max`).
  Starting values close to a limit have very small gradients and barely move,
  so widen the range if the global search puts a value near a limit.
