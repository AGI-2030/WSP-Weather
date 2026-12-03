FourCastNet v0 (AFNO), 6-hour model. The model has no time input.
State: 20 channels, 0.25 deg, 720 x 1440 (90N .. 89.75S), physical units, in scorecard order: u10 v10 t2m sp msl t850
u1000 v1000 z1000 u850 v850 z850 u500 v500 z500 t500 z50 r500 r850 tcwv. The adapter normalizes around the network.
Network: patch embedding (8x8) + position embedding -> 12 blocks on tokens [1, 90, 180, 768] -> linear head (no bias).
A block: norm1 -> spectral filter (2-D FFT, block-diagonal complex MLP per mode, soft threshold, inverse FFT; plus its
own pass-through) -> + residual -> norm2 -> MLP (768 -> 3072, GELU, 3072 -> 768) -> + residual.
Sites: `B<b>` = the output of block b ([1, 90, 180, 768]); `B<b>.mlp` = block b's MLP hidden activation after GELU
([1, 90, 180, 3072]).
Editable: blocks.<b>.*. Not editable: patch embedding, position embedding, head.
