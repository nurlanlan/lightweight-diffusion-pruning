import torch
from diffusers import UNet2DConditionModel

unet = UNet2DConditionModel.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    subfolder="unet",
    torch_dtype=torch.float32,
)

total_params = sum(p.numel() for p in unet.parameters())
print(f"Total U-Net parameters: {total_params/1e6:.1f}M")
print("=" * 50)

print("Down Blocks:")
for i, block in enumerate(unet.down_blocks):
    n = sum(p.numel() for p in block.parameters())
    print(f"  down_blocks[{i}]: {type(block).__name__:30s} {n/1e6:6.1f}M")

print("Mid block:")
n = sum(p.numel() for p in unet.mid_block.parameters())
print(f"  mid_block: {type(unet.mid_block).__name__:30s} {n/1e6:6.1f}M")

print("Up blocks:")
for i, block in enumerate(unet.up_blocks):
    n = sum(p.numel() for p in block.parameters())
    print(f"  up_blocks[{i}]: {type(block).__name__:30s} {n/1e6:6.1f}M")