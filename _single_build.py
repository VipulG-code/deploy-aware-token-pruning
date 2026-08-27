import sys, os
sys.path.insert(0, "src")
import torch
from deploy_pruning.models import build as M
from deploy_pruning.pruning import pruners
from deploy_pruning.deploy import tensorrt_onnx as T

idx = sys.argv[1]
name, ckpt, n_keep = "vit_base", "ckpt/vit_base_in100.pth", 128
img = M.img_size_for(name); prot = M.special_token_count(name)
total = M.num_patch_tokens(name, img) + prot
sample = torch.randn(4, 3, img, img)
m = M.build_model(name, num_classes=100, pretrained=True)
m = M.load_finetuned(m, ckpt)
m = pruners.apply_single_layer_prune(m, 3, total - n_keep, prot)
onnx = f"engines/proc/n128_{idx}.onnx"; eng = f"engines/proc/n128_{idx}.engine"
os.makedirs("engines/proc", exist_ok=True)
T.export_onnx(m, sample, onnx)
T.build_engine_api(onnx, eng, "fp16")
sz = os.path.getsize(eng) / 1e6
print(f"SIZE {sz:.0f}")
os.remove(onnx); os.remove(eng)
