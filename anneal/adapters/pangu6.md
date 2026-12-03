Pangu-Weather, 6-hour model (PyTorch port with the official weights). The model has no time input.
State: 69 channels, 0.25 deg, 721 x 1440, physical units: z q t u v at 13 levels (1000 .. 50 hPa), then msl u10 v10 t2m.
Normalization of the fields happens inside the network.
Network: patch embedding (4x4 horizontally, 2 levels) -> layer 0 (2 blocks, 8x181x360 tokens, 192 features) ->
downsample -> layer 1 (6 blocks, 8x91x180 tokens, 384) -> layer 2 (6 blocks) -> upsample -> layer 3 (2 blocks) ->
concatenation with layer 0's output -> output layer (patch recovery). A block is 3-D window attention with an
earth-specific position bias, then an MLP, each added to the stream after a LayerNorm.
Sites: `L<l>B<b>` = the output tokens of block b of layer l ([1, Z*H*W, C]; info['zhw'] gives Z, H, W).
Editable: backbone.layers.*, backbone.downsample.*, backbone.upsample.*. Not editable: patch embedding, output layer.
