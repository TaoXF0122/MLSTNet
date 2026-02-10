import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax
import math


class RelTemporalEncoding(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.time_mlp = nn.Linear(1, in_dim)

    def forward(self, x, t):
        return x + self.time_mlp(t.view(-1, 1))


def glorot(tensor):
    if tensor is not None:
        stdv = math.sqrt(6.0 / (tensor.size(-2) + tensor.size(-1)))
        tensor.data.uniform_(-stdv, stdv)


class HGTConv(MessagePassing):
    def __init__(self, in_dim, out_dim, num_types, num_relations, n_heads,
                 dropout=0.2, use_norm=True, use_RTE=True, **kwargs):
        super(HGTConv, self).__init__(node_dim=0, aggr='add', **kwargs)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_types = num_types
        self.num_relations = num_relations
        self.n_heads = n_heads
        self.d_k = out_dim // n_heads
        self.sqrt_dk = math.sqrt(self.d_k)
        self.use_norm = use_norm
        self.use_RTE = use_RTE

        self.k_linears = nn.ModuleList()
        self.q_linears = nn.ModuleList()
        self.v_linears = nn.ModuleList()
        self.a_linears = nn.ModuleList()
        self.norms = nn.ModuleList()
        for t in range(num_types):
            self.k_linears.append(nn.Linear(in_dim, out_dim))
            self.q_linears.append(nn.Linear(in_dim, out_dim))
            self.v_linears.append(nn.Linear(in_dim, out_dim))
            self.a_linears.append(nn.Linear(out_dim, out_dim))
            if use_norm:
                self.norms.append(nn.LayerNorm(out_dim))

        self.relation_pri = nn.Parameter(torch.ones(num_relations, n_heads))
        self.relation_att = nn.Parameter(torch.Tensor(num_relations, n_heads, self.d_k, self.d_k))
        self.relation_msg = nn.Parameter(torch.Tensor(num_relations, n_heads, self.d_k, self.d_k))
        self.skip = nn.Parameter(torch.ones(num_types))
        self.drop = nn.Dropout(dropout)

        if self.use_RTE:
            self.emb = RelTemporalEncoding(in_dim)

        glorot(self.relation_att)
        glorot(self.relation_msg)

    def forward(self, node_inp, node_type, edge_index, edge_type, edge_time):
        return self.propagate(edge_index,
                              node_inp=node_inp,
                              node_type=node_type,
                              edge_type=edge_type,
                              edge_time=edge_time)

    def message(self, edge_index_i, node_inp_i, node_inp_j,
                node_type_i, node_type_j, edge_type, edge_time):
        N = edge_index_i.size(0)
        res_att = node_inp_i.new_zeros(N, self.n_heads)
        res_msg = node_inp_i.new_zeros(N, self.n_heads, self.d_k)

        for s_type in range(self.num_types):
            sb = (node_type_j == s_type)
            k_lin = self.k_linears[s_type]
            v_lin = self.v_linears[s_type]
            for t_type in range(self.num_types):
                tb = sb & (node_type_i == t_type)
                q_lin = self.q_linears[t_type]
                for r_type in range(self.num_relations):
                    idx = tb & (edge_type == r_type)
                    if idx.sum() == 0:
                        continue
                    src = node_inp_j[idx]
                    tgt = node_inp_i[idx]
                    if self.use_RTE:
                        src = self.emb(src, edge_time[idx])
                    q = q_lin(tgt).view(-1, self.n_heads, self.d_k)
                    k = k_lin(src).view(-1, self.n_heads, self.d_k)
                    k = torch.bmm(k.transpose(1, 0), self.relation_att[r_type]).transpose(1, 0)
                    res_att[idx] = (q * k).sum(dim=-1) * self.relation_pri[r_type] / self.sqrt_dk
                    v = v_lin(src).view(-1, self.n_heads, self.d_k)
                    res_msg[idx] = torch.bmm(v.transpose(1, 0), self.relation_msg[r_type]).transpose(1, 0)

        self.att = softmax(res_att, edge_index_i)
        out = res_msg * self.att.view(-1, self.n_heads, 1)
        return out.view(-1, self.out_dim)

    def update(self, aggr_out, node_inp, node_type):
        aggr_out = F.gelu(aggr_out)
        res = node_inp.new_zeros(aggr_out.size(0), self.out_dim)
        for t_type in range(self.num_types):
            idx = (node_type == t_type)
            if idx.sum() == 0:
                continue
            h = self.drop(self.a_linears[t_type](aggr_out[idx]))
            α = torch.sigmoid(self.skip[t_type])
            combined = h * α + node_inp[idx] * (1 - α)
            res[idx] = self.norms[t_type](combined) if self.use_norm else combined
        return res


# === 封装调用函数 ===
def process_video_batch(frames, model):
    """
    frames: (B, F, H, W, C)
    model:  HGTConv instance
    returns: (B, H, W, C) output for last frame
    """
    B, F, H, W, C = frames.shape
    N = H * W

    all_node_inp, all_node_type = [], []
    all_edge_index, all_edge_type, all_edge_time = [], [], []
    offset = 0

    for b in range(B):
        node_feats = frames[b].view(F * N, C)
        node_types = torch.cat([torch.full((N,), i, dtype=torch.long) for i in range(F)])
        edge_index = []
        edge_type = []
        edge_time = []

        for f in range(F - 1):  # frame 0 and 1 → frame 2
            src = torch.arange(N) + f * N
            tgt = torch.arange(N) + (F - 1) * N
            edges = torch.stack([src, tgt], dim=0)
            edge_index.append(edges)
            edge_type.append(torch.full((N,), f, dtype=torch.long))
            edge_time.append(torch.full((N,), f, dtype=torch.float))

        edge_index = torch.cat(edge_index, dim=1) + offset
        edge_type = torch.cat(edge_type)
        edge_time = torch.cat(edge_time)

        all_node_inp.append(node_feats)
        all_node_type.append(node_types)
        all_edge_index.append(edge_index)
        all_edge_type.append(edge_type)
        all_edge_time.append(edge_time)
        offset += F * N

    node_inp = torch.cat(all_node_inp, dim=0)
    node_type = torch.cat(all_node_type, dim=0)
    edge_index = torch.cat(all_edge_index, dim=1)
    edge_type = torch.cat(all_edge_type, dim=0)
    edge_time = torch.cat(all_edge_time, dim=0)

    output = model(node_inp, node_type, edge_index, edge_type, edge_time)

    outputs = []
    for b in range(B):
        start = b * F * N + (F - 1) * N
        outputs.append(output[start:start + N].view(H, W, C))

    return torch.stack(outputs)  # (B, H, W, C)