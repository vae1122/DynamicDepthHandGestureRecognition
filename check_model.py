import torch
import os

model_files = [
    'model/nvgesture_resnext_1.0x_Depth_32_best.pth',
    'model/nv_resnetl_10_Depth_8.pth',
    'model/nv_resnext_101_Depth_32.pth'
]

for model_path in model_files:
    if os.path.exists(model_path):
        try:
            checkpoint = torch.load(model_path, weights_only=False)
            print(f"✓ {model_path} - VALID (size: {os.path.getsize(model_path) / (1024*1024):.2f} MB)")
            if isinstance(checkpoint, dict):
                print(f"  Keys: {list(checkpoint.keys())}")
        except Exception as e:
            print(f"✗ {model_path} - CORRUPTED: {str(e)}")
    else:
        print(f"✗ {model_path} - NOT FOUND")
