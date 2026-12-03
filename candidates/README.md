# Winning Weight-Programmed Candidates

Each directory contains the exact clean-room `make_candidate.py` builder synthesized during the formal development run (calibrated strictly on 2017–2018 states without backpropagation and checked for $g(0)=0$ and a near-zero response to a small input and parameter caps):

- **`sfno_Sb2_03/`** — SFNO winning checkpoint (`7,762` module parameters across Blocks `B1` and `B6`), accompanied by the verbatim Teacher diagnostic task cards (`taskcard_r1.md`, `taskcard_r2.md`).
- **`pangu6_Sb2_02/`** — Pangu-Weather 6h round-2 edit reported in the paper (`24,211` module parameters inside 3D Swin layer `L0B1`).
- **`pangu6_Sa3_01/`** — Pangu-Weather 6h round-3 edit the controller froze at the end of the run (`21,511` module parameters, one linear module inside `L0B1`).
- **`fcn_v0_Sb5_01/`** — FourCastNet v0 winning checkpoint (`49,995` module parameters + `1,536` interior MLP bias values across `B5`, `B10`, and `B1..B10.mlp`).
