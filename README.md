# DES Residual Stresses — Thermal FEA

Link : https://www.researchgate.net/publication/375181879_Efficient_residual_stress_modeling_for_large-format_polymer_composite_extrusion-based_additive_manufacturing

![alt text](DES_residual_stresses.png)

---

## Features

- 3D hexahedral (8-node) mesh support
- Element activation following a toolpath (birth-and-death technique)
- Conduction matrix assembly
- Convection and radiation boundary condition assembly
- Layer-by-layer mesh merging
- Temperature projection between nodes and integration points
- VTK output for post-processing (e.g. ParaView)
- Python driver using `scipy.integrate.solve_ivp` for time integration

---

## Project Structure

```
├── src/                  # Rust source (PyO3 extension module)
│   ├── lib.rs            # Module entry point
│   ├── pybridge.rs       # Python-facing API
│   ├── mesh.rs           # Mesh reading and geometry
│   ├── activation.rs     # Toolpath-driven element activation
│   ├── conduction.rs     # Stiffness matrix assembly
│   ├── convection.rs     # Convection/radiation assembly
│   ├── temperature.rs    # Temperature field utilities
│   ├── merge.rs          # Layer merging
│   ├── neighbors.rs      # KD-tree neighbor queries
│   ├── io.rs             # VTK file output
│   ├── quadrature.rs     # Gauss quadrature
│   └── types.rs          # Shared data types
├── python/
│   └── thermal_fea/
│       ├── __init__.py   # Python package, re-exports Rust functions
│       ├── driver.py     # Main simulation driver
│       └── test_and_plot.py
├── Cargo.toml
└── pyproject.toml
```

---

## Requirements

- Python >= 3.9
- Rust toolchain (stable)
- [Maturin](https://www.maturin.rs) >= 1.0
s
Python dependencies: `numpy`, `scipy`

---

## Build & Install

```bash
# Install maturin
pip install maturin

# Build and install the extension module in development mode
maturin develop

# Or build a wheel
maturin build --release
pip install target/wheels/*.whl
```

---

## Usage

```bash
python -m thermal_fea.driver \
    --nodes input_files/input_nodes.txt \
    --elements input_files/input_elements.txt \
    --toolpath input_files/box_event_series.txt \
    --output output_files/thermal_data_out_
```

Key material parameters (editable in `driver.py`):

| Parameter | Default | Description |
|---|---|---|
| `k` | 0.2 W/(m·K) | Thermal conductivity |
| `density` | 1100 kg/m³ | Material density |
| `cp` | 1200 J/(kg·K) | Specific heat |
| `h_conv` | 4.0 W/(m²·K) | Convection coefficient |
| `emissivity` | 0.9 | Surface emissivity |
| `t_extrusion` | 240 °C | Extrusion temperature |
| `t_ambient` | 25 °C | Ambient temperature |

---

## License

MIT
