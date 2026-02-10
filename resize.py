
import torch
from gcn_lib.time import HGTConv, process_video_batch

frames = torch.randn(3, 5, 64, 64, 80)

model = HGTConv(
    in_dim=80,
    out_dim=80,
    num_types=5,
    num_relations=4,
    n_heads=4,
    dropout=0.1
)

output = process_video_batch(frames, model)

print("输出 shape:", output.shape)