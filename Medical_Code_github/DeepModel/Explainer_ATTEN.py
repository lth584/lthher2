'''也可以基于 MultiheadAttention 的注意力矩阵做 Attention Rollout： Attention Rollout（只用注意力权重）'''
# 想回答「模型把这张图判成猫，它到底盯着哪儿？」→ Grad-CAM
# 想回答「ViT 的 patch 之间信息如何流动？」→ Attention Rollout
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from model3 import MultiModalClassifier
from torchvision.transforms.functional import to_pil_image, resize

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = MultiModalClassifier().to(device)
model.eval()

img = torch.randn(1, 3, 126, 126).to(device)
omics = torch.randn(1, 48).to(device)

# 1. 在 MultiHeadFusion 里保存注意力权重
attn_weights = []
def attn_hook(mdl, inp, out):
    # out[1] 就是注意力权重 [B, nhead, L, L]
    attn_weights.append(out[1])
handle = model.fusion_attn.mha.register_forward_hook(attn_hook)

# 2. 前向一次
with torch.no_grad():
    _ = model(img, omics)

# 3. 计算 rollout（平均所有头）
A = attn_weights[0].mean(dim=1)[0]            # [L, L]  L=4
# 只关心最后一层，且把 cls-token 与 patch 的关系取出来
# 这里 L=4（cls + att + omics1 + omics2），但图像 token 只有一个
# 如果想把 att 映射回 126×126，需要把 att 的空间位置展开
# 由于 att 只是 1×1 的 token，并不适合直接高分辨率可视化
# 因此 Attention Rollout 在这种「仅有 1 个 patch」场景效果一般
# 下面演示把 att 对应的那一格（index=1）的注意力展开
cls_to_att = A[0, 1]          # 标量
print('cls -> att token attention:', cls_to_att.item())

handle.remove()