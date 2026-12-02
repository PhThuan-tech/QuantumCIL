# --------------------------------------------------------------------------
# QKD (CVPR'26) - backbone HYBRID:
#   * ViT-B/16 đóng băng + 1 adapter / task, song song với MLP (paper Eq. 1: MLP(x) + ReLU(x W_down) W_up)
#   * Identifier lượng tử + anchor của TÁC GIẢ (backbone/qkd_identifier.py, chép nguyên văn) - đây là cái khớp
#     Table 4 của paper (6,188 tham số). Độ liên quan p_i = fidelity cao nhất với các anchor của task i;
#     alpha = softmax(p / tau)  (paper Eq. 12) dùng cho L_QKD / L_s (xem models/qkd.py).
# --------------------------------------------------------------------------
import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import PatchEmbed

from backbone.qkd_identifier import QuantumTaskIdentifier, quantum_state, task_fidelity


# ----------------------------------------------------------------- ViT + adapter
class QAdapter(nn.Module):
    """Eq. 1: ReLU(x W_down) W_up  (khởi tạo kiểu LoRA: up = 0 => ban đầu là identity)."""

    def __init__(self, d_model=768, bottleneck=64, dropout=0.1, scale=0.1, relu=True):
        super().__init__()
        self.relu = relu                        # True: Eq. 1 của paper; False: như code gốc (không ReLU)
        self.down = nn.Linear(d_model, bottleneck)
        self.up = nn.Linear(bottleneck, d_model)
        self.dropout, self.scale = dropout, scale
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        h = self.down(x)
        h = F.dropout(F.relu(h) if self.relu else h, self.dropout, self.training)
        return self.up(h) * self.scale


class Attention(nn.Module):
    def __init__(self, dim=768, heads=12):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(dim, dim) for _ in range(3))
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        sh = lambda t: t.view(B, N, self.heads, C // self.heads).transpose(1, 2)
        o = F.scaled_dot_product_attention(sh(self.q_proj(x)), sh(self.k_proj(x)), sh(self.v_proj(x)))
        return self.proj(o.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, dim=768, heads=12, mlp_ratio=4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.fc1, self.fc2 = nn.Linear(dim, dim * mlp_ratio), nn.Linear(dim * mlp_ratio, dim)

    def forward(self, x, adapter=None):
        x = x + self.attn(self.norm1(x))
        h = self.fc2(F.gelu(self.fc1(self.norm2(x))))
        if adapter is not None:                 # nhánh adapter song song với MLP
            h = h + adapter(x)
        return x + h


# ----------------------------------------------------------------- QKD network
class QKDViT(nn.Module):
    def __init__(self, num_classes, max_tasks=10, adapter_dim=64, adapter_scale=0.1, adapter_dropout=0.1,
                 n_qubits=3, q_layers=3, anchors_per_task=5, ema_decay=0.99, depth=12, dim=768, heads=12,
                 adapter_relu=True):
        super().__init__()
        self.dim, self.depth = dim, depth
        self._ad_cfg = (dim, adapter_dim, adapter_dropout, adapter_scale, adapter_relu)
        self.patch_embed = PatchEmbed(img_size=224, patch_size=16, in_chans=3, embed_dim=dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, dim))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, num_classes)
        self.adapters = nn.ModuleList()                         # adapter đã train xong (đóng băng)
        self.cur_adapter = self.new_adapter()                   # adapter của task hiện tại
        self.quantum_identifier = QuantumTaskIdentifier(        # của tác giả
            feature_dim=dim, n_qubits=n_qubits, n_layers=q_layers, max_tasks=max_tasks,
            anchors_per_task=anchors_per_task, ema_decay=ema_decay)
        self.out_dim = dim

    # --- adapters
    def new_adapter(self):
        d, r, p, s, relu = self._ad_cfg
        return nn.ModuleList([QAdapter(d, r, p, s, relu) for _ in range(self.depth)])

    @torch.no_grad()
    def finish_task(self):
        self.adapters.append(copy.deepcopy(self.cur_adapter).requires_grad_(False).eval())
        self.cur_adapter = self.new_adapter().to(self.head.weight.device)
        return len(self.adapters) - 1

    # --- feature extraction
    def encode(self, x, adapter=None):
        B = x.shape[0]
        t = torch.cat([self.cls_token.expand(B, -1, -1), self.patch_embed(x)], dim=1) + self.pos_embed
        for i, blk in enumerate(self.blocks):
            t = blk(t, None if adapter is None else adapter[i])
        return self.norm(t)[:, 0]

    # --- routing (vector hoá, cùng ngữ nghĩa predict_task của tác giả)
    @torch.no_grad()
    def route(self, h, T, threshold=0.5):
        """h [B,768] fp32 -> (fid [B,T], task dự đoán [B]). Nhiều hơn 1 task: chọn task có fidelity anchor lớn nhất;
        độ tin cậy < threshold thì gán task mới nhất (đúng như code gốc)."""
        with torch.autocast(device_type=h.device.type, enabled=False):
            fid = task_fidelity(self.quantum_identifier, quantum_state(self.quantum_identifier, h))[:, :T]
        sel = fid.argmax(-1)
        sel[fid.max(-1).values.clamp_min(0.1) < threshold] = T - 1
        return fid, sel

    @torch.no_grad()
    def predict(self, x, mode="select", tau=1.0, input_adapter=True):
        """Suy luận. Đặc trưng cho identifier = f(x;A_1) (paper Eq. 2 / Table 5) nếu input_adapter, ngược lại
        = backbone không adapter (đúng như code gốc). Chọn adapter của task dự đoán, hoặc trộn theo alpha."""
        T = len(self.adapters)
        h1 = self.encode(x, self.adapters[0]).float()
        if T == 1:
            return self.head(h1), torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        hq = h1 if input_adapter else self.encode(x).float()
        fid, sel = self.route(hq, T)
        if mode == "fuse":
            alpha = torch.softmax(fid / tau, dim=-1)
            feats = sum(alpha[:, i:i + 1] * (h1 if i == 0 else self.encode(x, self.adapters[i]).float())
                        for i in range(T))
        else:
            feats = h1.clone()
            for k in sel.unique().tolist():
                if k != 0:
                    m = sel == k
                    feats[m] = self.encode(x[m], self.adapters[k]).float()
        return self.head(feats), sel


# ----------------------------------------------------------------- nạp trọng số ViT
def load_pretrained(model, path):
    """Nạp ViT-B/16 (timm .safetensors / .npz của Google / .pth) vào QKDViT; chỉ head+adapter+identifier được thiếu."""
    import timm
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(path)
    elif path.endswith((".npz", ".npy")):
        ref = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=0)
        timm.models.load_checkpoint(ref, path, strict=False)
        sd = ref.state_dict()
    else:
        sd = torch.load(path, map_location="cpu")
        sd = sd.get("state_dict", sd.get("model", sd))
    D = model.dim
    out = {}
    for k, v in sd.items():
        if k.startswith(("head", "pre_logits")):
            continue
        if "attn.qkv." in k:
            n = "weight" if k.endswith("weight") else "bias"
            for name, part in zip(("q_proj", "k_proj", "v_proj"), v.split(D, dim=0)):
                out[k.replace(f"qkv.{n}", f"{name}.{n}")] = part
        else:
            out[k.replace("mlp.fc", "fc")] = v
    msg = model.load_state_dict(out, strict=False)
    own = ("head", "cur_adapter", "adapters", "quantum_")
    missing = [k for k in msg.missing_keys if not k.startswith(own)]
    assert not missing and not msg.unexpected_keys, (missing, msg.unexpected_keys)
    return msg
