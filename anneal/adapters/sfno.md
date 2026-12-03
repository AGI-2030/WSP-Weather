SFNO (Spherical Fourier Neural Operator; NVIDIA's sfno_73ch_small package, makani implementation), 6-hour step.
State: 73 channels, 0.25 deg, 721 x 1440 (90N .. 90S), physical units: u10 v10 u100m v100m t2m sp msl tcwv, then u v z t q
at 13 levels (50 .. 1000 hPa). The wrapper normalizes the state, appends 4 input channels (cosine of the solar zenith
angle at the valid time, orography, land mask), runs the network and de-normalizes; the output is the next state.
Network: encoder (1x1 convolution, 77 -> 384 features) -> 8 blocks -> decoder (1x1, 384 -> 73), plus a 1x1 map of the
input added at the end. Block 0 maps the 721 x 1440 grid to an internal 240 x 480 Gaussian grid, block 7 maps back;
blocks 1-6 work on 384 features at 240 x 480. A block: spherical-harmonic transform, per degree l a 384 x 384 complex
matrix (the bulk of the parameters, `filter.filter.weight`), inverse transform; instance norm; GELU; MLP (1x1 384 -> 768,
GELU, 768 -> 384); instance norm; plus a 1x1 skip map of the block's input (`outer_skip`).
Sites: `B<b>` = the output of block b ([1, 384, 240, 480]; block 7: [1, 384, 721, 1440]); `B<b>.mlp` = the hidden
activation of block b's MLP after its GELU ([1, 768, 240, 480]).
Editable: every parameter of blocks.0 .. blocks.7. Not editable: encoder, decoder, the final input map, the statistics.
A process needs about 15 GB of GPU memory.
