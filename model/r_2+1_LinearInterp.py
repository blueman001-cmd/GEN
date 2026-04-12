# MepoGNN.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# 统一的帮助函数
def _squeeze_last(x):
    return x.squeeze(-1) if x.dim() == 5 and x.size(-1) == 1 else x

def _sample_mask_idx(T, device):
    start = torch.randint(0, T - 2 + 1, (1,), device=device).item()
    block = torch.arange(start, start + 2, device=device)
    extra = torch.randint(0, T, (1,), device=device)
    idx = torch.unique(torch.cat([block, extra]), sorted=True)
    while idx.numel() < 3:
        extra = torch.randint(0, T, (1,), device=device)
        idx = torch.unique(torch.cat([idx, extra]), sorted=True)
    return idx.sort().values

# ===========================
# Ⅰ. 数学方法（3）
# ===========================

class GraphImputerLinearInterp(nn.Module):
    """
    线性插值：按边逐序列，对缺失日用相邻观测日做线性插值；端点用最近邻外推
    """
    def __init__(self, in_len: int):
        super().__init__()
        self.in_len = in_len

    def forward(self, od_in: torch.Tensor):
        od_in = _squeeze_last(od_in)
        B, T, N, _ = od_in.shape
        device = od_in.device

        miss_idx = _sample_mask_idx(T, device)
        od_masked = od_in.clone()
        od_masked[:, miss_idx, :, :] = 0.0

        # flatten 到 (B*N*N, T)
        seq = od_masked.permute(0,2,3,1).contiguous().view(B*N*N, T)
        # observed mask
        obs = torch.ones(T, device=device, dtype=torch.bool)
        obs[miss_idx] = False

        t = torch.arange(T, device=device).float()
        # 预先取得观测索引与值
        t_obs = t[obs]                     # (To,)
        # 最近邻外推：为每个 t 找到左、右观测点
        # 左侧索引
        left_idx = torch.searchsorted(t_obs, t.clamp(max=t_obs[-1]), right=True) - 1
        left_idx = left_idx.clamp(min=0)
        # 右侧索引
        right_idx = torch.searchsorted(t_obs, t.clamp(min=t_obs[0]), right=False)
        right_idx = right_idx.clamp(max=t_obs.numel()-1)

        tL = t_obs[left_idx]   # (T,)
        tR = t_obs[right_idx]  # (T,)
        # 权重（当 tL==tR 时，wL=1，退化为最近邻）
        denom = (tR - tL).clamp(min=1e-6)
        wL = (tR - t) / denom
        wR = 1.0 - wL

        # 取对应的观测值 V(tL), V(tR)
        y_obs = seq[:, obs]  # (BEE, To)
        yL = y_obs.gather(1, left_idx.unsqueeze(0).expand(y_obs.size(0), -1))
        yR = y_obs.gather(1, right_idx.unsqueeze(0).expand(y_obs.size(0), -1))
        interp = wL.unsqueeze(0) * yL + wR.unsqueeze(0) * yR  # (BEE, T)

        # 只更新缺失日
        seq[:, miss_idx] = interp[:, miss_idx]
        od_filled = seq.view(B, N, N, T).permute(0,3,1,2).contiguous()
        return od_filled, miss_idx

# -----------------------------
# GAT 层（只在给定邻接的边上做注意力汇聚）
# -----------------------------
class SimpleGATLayer(nn.Module):
    """
    简化版 GAT：直接使用每日 OD 流量矩阵作为边权重，不计算注意力。
    也可理解为 Weighted GraphConv（带多头线性映射）
    """
    def __init__(self, in_dim, out_dim, heads=2, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.lin = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)

    def forward(self, x, A):
        """
        x: (B, N, F)
        A: (B, N, N)  — 每天的 OD 流量矩阵，非负，代表边权重
        """
        B, N, _ = x.shape

        # 节点线性映射 + 多头展开
        h = self.lin(x).view(B, N, self.heads, -1)  # (B,N,H,D)
        h = self.dropout(h)

        # 对每个节点 j：聚合所有入边 i→j 的消息
        # msg_j = Σ_i (A_ij * h_i)
        # 形状对齐: (B,N,N,1,1)*(B,N,H,D)
        msg = torch.einsum('bij,bihd->bjhd', A, h)  # (B,N,H,D)

        out = msg.reshape(B, N, -1)  # (B,N,H*D)
        return out



# -----------------------------
# 参数网络：逐日 GAT → 时序 GRU → 预测 β/γ（out_len步）
# -----------------------------
class GATGRUParamNet(nn.Module):
    def __init__(self, in_node_dim: int, gat_hidden: int, gat_heads: int, gru_hidden: int, out_len: int, dropout=0.1):
        super().__init__()
        self.gat1 = SimpleGATLayer(in_node_dim, gat_hidden, heads=gat_heads, dropout=dropout)
        self.gat2 = SimpleGATLayer(gat_hidden * gat_heads, gat_hidden, heads=1, dropout=dropout)
        self.gru = nn.GRU(input_size=gat_hidden, hidden_size=gru_hidden, batch_first=True)
        # 将每个节点的最终隐藏态映射到 out_len 步的 β 与 γ
        self.beta_head = nn.Sequential(nn.Linear(gru_hidden, out_len), nn.Sigmoid())
        self.gamma_head = nn.Sequential(nn.Linear(gru_hidden, out_len), nn.Sigmoid())

    def forward(self, x_node, od_hist):
        """
        x_node: (B, C, N, Tin)   — 与原 Main 保持一致
        od_hist: (B, Tin, N, N)  — 复原后的动态图（历史Tin天）
        返回:
          beta:  (B, out_len, N)
          gamma: (B, out_len, N)
        """
        B, C, N, Tin = x_node.shape
        # (B, Tin, N, C)
        x_seq = x_node.permute(0, 3, 2, 1).contiguous()
        feats_t = []
        for t in range(Tin):
            xt = x_seq[:, t, :, :]          # (B,N,C)
            At = od_hist[:, t, :, :]        # (B,N,N)
            ht = self.gat1(xt, At)
            ht = self.gat2(ht, At)          # (B,N,gat_hidden)
            feats_t.append(ht)
        # 堆叠成时序：(B, Tin, N, F) → (B*N, Tin, F)
        H = torch.stack(feats_t, dim=1)                 # (B,Tin,N,F)
        H = H.transpose(1, 2).contiguous().view(B * N, Tin, -1)
        # GRU
        _, hN = self.gru(H)                             # hN: (1, B*N, gru_hidden)
        hN = hN.squeeze(0).view(B, N, -1)               # (B,N,gru_hidden)
        # heads
        beta = self.beta_head(hN)                       # (B,N,out_len)
        gamma = self.gamma_head(hN)                     # (B,N,out_len)
        # 调整到 (B, out_len, N)
        beta = beta.transpose(1, 2).contiguous()
        gamma = gamma.transpose(1, 2).contiguous()
        return beta, gamma

# -----------------------------
# Mepopulation SIR 单步
# -----------------------------
class SIRcell(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, beta_t, gamma_t, mob_t, SIR_prev):
        """
        beta_t/gamma_t: (B, N)         — t+1 时刻的参数
        mob_t:          (B, N, N)      — t+1 时刻的传播图（非负）
        SIR_prev:       (B, N, 3)      — 上一时刻 [S,I,R]
        返回 NSIR:      (B, N, 4)      — [I_new, S_t, I_t, R_t]
        """
        B, N = beta_t.shape
        S = SIR_prev[..., 0:1]  # (B,N,1)
        I = SIR_prev[..., 1:1+1]
        R = SIR_prev[..., 2:2+1]
        pop = (S + I + R).expand(-1, N, N)
        # 双向传播项（与原文实现一致的对称项）
        prop = (mob_t / (pop + 1e-8) * I.expand(-1, N, N)).sum(1) + \
               (mob_t / (pop + 1e-8) * I.expand(-1, N, N).transpose(1, 2)).sum(2)
        prop = prop.unsqueeze(-1)  # (B,N,1)

        beta_t = beta_t.unsqueeze(-1)   # (B,N,1)
        gamma_t = gamma_t.unsqueeze(-1) # (B,N,1)

        I_new = beta_t * prop           # (B,N,1)
        R_t = I * gamma_t + R
        I_t = I + I_new - I * gamma_t
        S_t = S - I_new

        return torch.cat([I_new, S_t, I_t, R_t], dim=-1)

# -----------------------------
# 顶层模型：GAT+GRU 参数学习 + 图生成 + Metapopulation SIR
# -----------------------------
class mepognn(nn.Module):
    def __init__(
        self,
        num_nodes,            # N
        adpinit,              # 保留形参以兼容，但不会使用
        glm_type,             # 兼容 'Dynamic'/'Adaptive'，但实际仅使用动态图
        dropout=0.9,
        in_dim=4,             # x_node 通道数
        in_len=14,
        out_len=14,
        gat_hidden=32,
        gat_heads=1,
        gru_hidden=128,
    ):
        super().__init__()
        assert glm_type in ['Dynamic', 'Adaptive'], "仅保留两种标志以兼容入口；本实现忽略通勤图，只使用动态图。"
        self.N = num_nodes
        self.in_len = in_len
        self.out_len = out_len

        # 图生成（3天随机遮盖并复原）
        self.imputer = GraphImputerLinearInterp(in_len=in_len)

        # 参数学习：GAT(逐日) + GRU(跨日) → β/γ
        self.param_net = GATGRUParamNet(
            in_node_dim=in_dim, gat_hidden=gat_hidden, gat_heads=gat_heads,
            gru_hidden=gru_hidden, out_len=out_len, dropout=dropout
        )

        # 未来传播图生成：learnable time weights L，Softmax 行归一化
        self.inc_init = nn.Parameter(torch.empty(out_len, in_len))
        nn.init.normal_(self.inc_init, 1.0, 0.01)

        self.SIRcell = SIRcell()
        self.od_scale_factor = 3.0  # 与原实现保持同量级缩放

    def forward(self, x_node, SIR, od, max_od):
        """
        x_node: (B, C, N, Tin)
        SIR:    (B, Tin, N, 3)
        od:     (B, Tin, N, N, 1) or (B, Tin, N, N)   — 归一化后
        max_od: 标量（训练集上的最大 OD 值），用于反归一化缩放
        返回:
          outputs: (B, out_len, N, 1)  — 未来每天新增感染
        """
        B = x_node.size(0)
        Tin = self.in_len
        Tout = self.out_len

        # 准备动态图：去掉末维，得到 (B,Tin,N,N)
        od = _squeeze_last(od)

        # === 1) 图生成模块：随机遮盖3天，BiGRU补全 ===
        od_filled, miss_idx = self.imputer(od)   # (B,Tin,N,N)

        # === 2) 时空学习模块：逐日GAT + GRU → β/γ ===
        beta, gamma = self.param_net(x_node, od_filled)    # (B,Tout,N), (B,Tout,N)

        # === 3) 为 SIR 生成未来传播图：L @ od_hist ===
        L = torch.softmax(self.inc_init, dim=1)            # (Tout, Tin)
        mob_future = torch.einsum('kt, btij -> bkij', L, od_filled)  # (B,Tout,N,N)

        # 反归一化并做一个尺度放大，与原实现一致
        mob_future = mob_future * (max_od * self.od_scale_factor)

        # === 4) 逐日 Metapopulation SIR 递推 ===
        outputs = []
        SIR_t = SIR[:, -1, ...]  # 取最后观测日作为初始状态 (B,N,3)
        for t in range(Tout):
            NSIR = self.SIRcell(beta[:, t, :], gamma[:, t, :], mob_future[:, t, :, :], SIR_t)
            SIR_t = NSIR[..., 1:]                 # 更新为 [S, I, R]
            outputs.append(NSIR[..., [0]])        # 只收集 I_new

        outputs = torch.stack(outputs, dim=1)      # (B,Tout,N,1)
        return outputs  