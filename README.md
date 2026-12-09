# Osmotically Induced Shape Changes in Membrane Vesicles

This repository contains coarse-grained molecular dynamics simulation 
inputs and analysis scripts associated with the manuscript:

**Osmotically Induced Shape Changes in Membrane Vesicles**

Rajiv G. Pereira, Biswaroop Mukherjee, Sanjeev Gautam, 
Mattiangelo D'Agnese, Subhadip Biswas, Rachel Meeker, 
and Buddhapriya Chakrabarti (2026).

- [arXiv](https://arxiv.org/abs/2604.01435)
- [bioRxiv](https://doi.org/10.64898/2026.04.03.716363)

## Repository Structure

```text
osmotic-vesicle-simulations/
├── README.md
├── codes/
│   ├── runvesicle.in.min
│   ├── runvesicle.in.eq_nvt
│   ├── runvesicle.in.prod
│   ├── tabulated_potential.dat
│   └── vesicle.data
└── analysis/
    ├── asphericity/
    ├── fluc_spectrum/
    ├── pressure/
    ├── shapes/
    └── volume/
```

## Simulation Files

| File | Description |
| --- | --- |
| `runvesicle.in.min` | Energy minimization |
| `runvesicle.in.eq_nvt` | NVT equilibration |
| `runvesicle.in.prod` | Production molecular dynamics |
| `tabulated_potential.dat` | Tabulated interaction potentials |
| `vesicle.data` | Initial coarse-grained vesicle configuration |

## Software

- LAMMPS
- Python

## Code Development

Simulation inputs and analysis scripts developed by 
[Sanjeev Gautam](https://github.com/skg43) in the 
Chakrabarti Lab at Kansas State University.

## Citation

If you use the simulation inputs or analysis scripts in this 
repository, please cite the associated manuscript.
