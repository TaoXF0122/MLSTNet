# Copyright (c) MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import torch.nn as nn
import torch 
from functools import partial
from thop import profile
import torch.nn.functional as F 
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import math
import numpy as np
# Load model directly
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation, SegformerConfig
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from einops import rearrange, repeat
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
except:
    pass


# class SelectiveScanFn(torch.autograd.Function):
#
#     @staticmethod
#     def forward(ctx, u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
#                 return_last_state=False):
#         if u.stride(-1) != 1:
#             u = u.contiguous()
#         if delta.stride(-1) != 1:
#             delta = delta.contiguous()
#         if D is not None:
#             D = D.contiguous()
#         if B.stride(-1) != 1:
#             B = B.contiguous()
#         if C.stride(-1) != 1:
#             C = C.contiguous()



#             z = z.contiguous()
#         if B.dim() == 3:
#             B = rearrange(B, "b dstate l -> b 1 dstate l")
#             ctx.squeeze_B = True
#         if C.dim() == 3:
#             C = rearrange(C, "b dstate l -> b 1 dstate l")
#             ctx.squeeze_C = True
#         out, x, *rest = selective_scan_cuda.fwd(u, delta, A, B, C, D, z, delta_bias, delta_softplus)
#         ctx.delta_softplus = delta_softplus
#         ctx.has_z = z is not None
#         last_state = x[:, :, -1, 1::2]  # (batch, dim, dstate)
#         if not ctx.has_z:
#             ctx.save_for_backward(u, delta, A, B, C, D, delta_bias, x)
#             return out if not return_last_state else (out, last_state)
#         else:
#             ctx.save_for_backward(u, delta, A, B, C, D, z, delta_bias, x, out)
#             out_z = rest[0]
#             return out_z if not return_last_state else (out_z, last_state)
#
#     @staticmethod
#     def backward(ctx, dout, *args):
#         if not ctx.has_z:
#             u, delta, A, B, C, D, delta_bias, x = ctx.saved_tensors
#             z = None
#             out = None
#         else:
#             u, delta, A, B, C, D, z, delta_bias, x, out = ctx.saved_tensors
#         if dout.stride(-1) != 1:
#             dout = dout.contiguous()
#         # The kernel supports passing in a pre-allocated dz (e.g., in case we want to fuse the
#         # backward of selective_scan_cuda with the backward of chunk).
#         # Here we just pass in None and dz will be allocated in the C++ code.
#         du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda.bwd(
#             u, delta, A, B, C, D, z, delta_bias, dout, x, out, None, ctx.delta_softplus,
#             False  # option to recompute out_z, not used here
#         )
#         dz = rest[0] if ctx.has_z else None
#         dB = dB.squeeze(1) if getattr(ctx, "squeeze_B", False) else dB
#         dC = dC.squeeze(1) if getattr(ctx, "squeeze_C", False) else dC
#         return (du, ddelta, dA, dB, dC,
#                 dD if D is not None else None,
#                 dz,
#                 ddelta_bias if delta_bias is not None else None,
#                 None,
#                 None)
#
#
# def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
#                       return_last_state=False):
#     """if return_last_state is True, returns (out, last_state)
#     last_state has shape (batch, dim, dstate). Note that the gradient of the last state is
#     not considered in the backward pass.
#     """
#     return selective_scan_ref(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state)
#
#
# def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
#                        return_last_state=False):
#     """
#     u: r(B D L)
#     delta: r(B D L)
#     A: c(D N) or r(D N)
#     B: c(D N) or r(B N L) or r(B N 2L) or r(B G N L) or (B G N L)
#     C: c(D N) or r(B N L) or r(B N 2L) or r(B G N L) or (B G N L)
#     D: r(D)
#     z: r(B D L)
#     delta_bias: r(D), fp32
#     out: r(B D L)
#     last_state (optional): r(B D dstate) or c(B D dstate)
#     """
#     dtype_in = u.dtype
#     u = u.float()
#     delta = delta.float()
#     if delta_bias is not None:
#         delta = delta + delta_bias[..., None].float()
#     if delta_softplus:
#         delta = F.softplus(delta)
#     batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
#     is_variable_B = B.dim() >= 3
#     is_variable_C = C.dim() >= 3
#     if A.is_complex():
#         if is_variable_B:
#             B = torch.view_as_complex(rearrange(B.float(), "... (L two) -> ... L two", two=2))
#         if is_variable_C:
#             C = torch.view_as_complex(rearrange(C.float(), "... (L two) -> ... L two", two=2))
#     else:
#         B = B.float()
#         C = C.float()
#     x = A.new_zeros((batch, dim, dstate))
#     ys = []
#     deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
#     if not is_variable_B:
#         deltaB_u = torch.einsum('bdl,dn,bdl->bdln', delta, B, u)
#     else:
#         if B.dim() == 3:
#             deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)
#         else:
#             B = repeat(B, "B G N L -> B (G H) N L", H=dim // B.shape[1])
#             deltaB_u = torch.einsum('bdl,bdnl,bdl->bdln', delta, B, u)
#     if is_variable_C and C.dim() == 4:
#         C = repeat(C, "B G N L -> B (G H) N L", H=dim // C.shape[1])
#     last_state = None
#     for i in range(u.shape[2]):
#         x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
#         if not is_variable_C:
#             y = torch.einsum('bdn,dn->bd', x, C)
#         else:
#             if C.dim() == 3:
#                 y = torch.einsum('bdn,bn->bd', x, C[:, :, i])
#             else:
#                 y = torch.einsum('bdn,bdn->bd', x, C[:, :, :, i])
#         if i == u.shape[2] - 1:
#             last_state = x
#         if y.is_complex():
#             y = y.real * 2
#         ys.append(y)
#     y = torch.stack(ys, dim=2)  # (batch dim L)
#     out = y if D is None else y + u * rearrange(D, "d -> d 1")
#     if z is not None:
#         out = out * F.silu(z)
#     out = out.to(dtype=dtype_in)
#     return out if not return_last_state else (out, last_state)



class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=2, padding=1, dilation=1, groups=1,
                 bias=True, dropout=0, norm=nn.BatchNorm3d, act_func=nn.ReLU):
        super(ConvLayer, self).__init__()
        self.dropout = nn.Dropout2d(dropout, inplace=False) if dropout > 0 else None
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=(1, kernel_size, kernel_size),
            stride=(1, stride, stride),
            padding=(0, padding, padding),
            dilation=(dilation, dilation, dilation),
            groups=groups,
            bias=bias,
        )
        self.norm = norm(num_features=out_channels) if norm else None
        self.act = act_func() if act_func else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.conv(x)
        if self.norm:
            x = self.norm(x)
        if self.act:
            x = self.act(x)
        return x


class SS2D(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            # d_state="auto", # 20240109
            d_conv=3,
            expand=2,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        # self.d_state = math.ceil(self.d_model / 6) if d_state == "auto" else d_model # 20240109
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs).to('cuda:0')
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        ).to('cuda:0')
        self.act = nn.SiLU()

        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0)).to('cuda:0')  # (K=4, N, inner)
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0)).to('cuda:0')  # (K=4, inner, rank)
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0)).to('cuda:0')  # (K=4, inner)
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)  # (K=4, D, N)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)  # (K=4, D, N)

        # self.selective_scan = selective_scan_fn
        self.forward_core = self.forward_corev0

        self.out_norm = nn.LayerNorm(self.d_inner).to('cuda:0')
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs).to('cuda:0')
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        # Initialize special dt projection to preserve variance at initialization
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        # Initialize dt bias so that F.softplus(dt_bias) is between dt_min and dt_max
        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        # Our initialization would set all Linear.bias to zero, need to mark this one as _no_reinit
        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        # S4D real initialization
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)  # Keep A_log in fp32
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        # D "skip" parameter
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)  # Keep in fp32
        D._no_weight_decay = True
        return D

    def forward_corev0(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (b, k, d, l)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        # dts = dts + self.dt_projs_bias.view(1, K, -1, 1)

        xs = xs.float().view(B, -1, L)  # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1).to('cuda:0')  # (k * d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state).to('cuda:0')  # (k * d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)

        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    # an alternative to forward_corev1
    def forward_corev1(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)],
                             dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)  # (b, k, d, l)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        # dts = dts + self.dt_projs_bias.view(1, K, -1, 1)

        xs = xs.float().view(B, -1, L)  # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L)  # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L)  # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1)  # (k * d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)  # (k * d)

        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def forward(self, x, H, W, relative_pos=None):
        # B, N, C = x.shape
        # # print('x input',x.shape)
        # x = x.permute(0, 2, 1).reshape(B, H, W, C)

        B, H, W, C = x.shape
        x = x.to('cuda:0')
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)  # (b, h, w, d)

        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))  # (b, d, h, w)
        y1, y2, y3, y4 = self.forward_core(x)
        assert y1.dtype == torch.float32
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        out = out.reshape(B, H*W, C)
        # print('x output',out.shape)
        return out

class RoPE(torch.nn.Module):
    r"""Rotary Positional Embedding.
    """
    def __init__(self, shape, base=10000):
        super(RoPE, self).__init__()

        channel_dims, feature_dim = shape[1:-1], shape[-1]
        k_max = feature_dim // (2 * len(channel_dims))

        assert feature_dim % k_max == 0

        # angles
        theta_ks = 1 / (base ** (torch.arange(k_max) / k_max))
        angles = torch.cat([t.unsqueeze(-1) * theta_ks for t in torch.meshgrid([torch.arange(d) for d in channel_dims], indexing='ij')], dim=-1)

        # rotation
        rotations_re = torch.cos(angles).unsqueeze(dim=-1)
        rotations_im = torch.sin(angles).unsqueeze(dim=-1)
        rotations = torch.cat([rotations_re, rotations_im], dim=-1)
        self.register_buffer('rotations', rotations)

    def forward(self, x):
        if x.dtype != torch.float32:
            x = x.to(torch.float32)
        x = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2))
        pe_x = torch.view_as_complex(self.rotations) * x
        return torch.view_as_real(pe_x).flatten(-2)


class LinearAttention(nn.Module):
    r""" Linear Attention with LePE and RoPE.

    Args:
        dim (int): Number of input channels.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
    """

    def __init__(self, dim, input_resolution, num_heads, qkv_bias=True, **kwargs):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.qk = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.elu = nn.ELU()
        self.lepe = nn.Conv3d(dim, dim, 3, padding=1, groups=dim)
        self.rope = RoPE(shape=(4, input_resolution[0], input_resolution[1], dim))

    def forward(self, x, nf):
        """
        Args:
            x: input features with shape of (B, N, C)
        """
        b, n, c = x.shape
        h = int((n/nf) ** 0.5)
        w = int((n/nf) ** 0.5)
        num_heads = self.num_heads
        head_dim = c // num_heads

        qk = self.qk(x).reshape(b, n, 2, c).permute(2, 0, 1, 3)
        q, k, v = qk[0], qk[1], x
        # q, k, v: b, n, c

        q = self.elu(q) + 1.0
        k = self.elu(k) + 1.0
        q_rope = self.rope(q.reshape(b, nf, h, w, c)).reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)
        k_rope = self.rope(k.reshape(b, nf, h, w, c)).reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)
        q = q.reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)
        k = k.reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)
        v = v.reshape(b, n, num_heads, head_dim).permute(0, 2, 1, 3)

        z = 1 / (q @ k.mean(dim=-2, keepdim=True).transpose(-2, -1) + 1e-6)
        kv = (k_rope.transpose(-2, -1) * (n ** -0.5)) @ (v * (n ** -0.5))
        x = q_rope @ kv * z

        x = x.transpose(1, 2).reshape(b, n, c)
        v = v.transpose(1, 2).reshape(b, nf, h, w, c).permute(0, 4, 1, 2, 3)
        x = x + self.lepe(v).permute(0, 2, 3, 4, 1).reshape(b, n, c)

        return x

    def extra_repr(self) -> str:
        return f'dim={self.dim}, num_heads={self.num_heads}'


class SlidingWindowAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, window_size, depth):
        """
        滑动窗口注意力机制
        Args:
            embed_dim: 词嵌入维度 d
            num_heads: 注意力头的数量 h
            window_size: 滑动窗口大小 w
        """
        super(SlidingWindowAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = embed_dim // num_heads  # 每个头的维度
        self.depth = depth
        assert self.head_dim * num_heads == embed_dim, "embed_dim 必须是 num_heads 的整数倍"

        # 线性投影层
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.o_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x, nf):
        """
        前向传播
        Args:
            x: 输入张量 [batch, seq_len, embed_dim]

        Returns:
            输出张量 [batch, seq_len, embed_dim]
        """
        batch_size, seq_len, _ = x.shape
        H = int((seq_len / nf) ** 0.5)

        # 计算 Q, K, V
        Q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [b, h, seq, d]
        K = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        tensor_list = []
        # 初始化注意力矩阵
        attn_scores = torch.full((batch_size, self.num_heads, nf, nf), float("-inf"), device=x.device)
        # 计算滑动窗口注意力
        for i in range(H*H):
            start = i*nf
            end = start+nf
            kk = K[:, :, start:end, :].transpose(-2, -1)
            k = Q[:, :, start:end, :]
            kkk = torch.matmul(k,kk)
            attn_scores = kkk.squeeze(2)
            attn_scores /= self.head_dim ** 0.5
            attn_weights = F.softmax(attn_scores,dim=-1)
            attn_scores = torch.full((batch_size, self.num_heads, nf, nf), float("-inf"), device=x.device)
            matrix =  torch.matmul(attn_weights, V[:,:,start:end,:])
            tensor_list.append(matrix)

        output = torch.cat(tensor_list, dim=2)
        # 重新排列形状
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        output = self.o_proj(output)# 线性变换回原始维度
        C = output.shape[2]
        if self.depth == 0:
            output = output.reshape(batch_size, H * H, nf, C)
            output = output.reshape(batch_size, H, H, nf, C).permute(0, 4, 3, 1, 2)
            output = F.interpolate(output, scale_factor= 8, mode='trilinear', align_corners=False)
            output = F.avg_pool3d(output, kernel_size=(8,1,1), stride=(8,1,1))
            output = output.view(batch_size,64,nf,80,80).flatten(2).permute(0, 2, 1)
        if self.depth == 1:
            output = output.reshape(batch_size, H * H, nf, C)
            output = output.reshape(batch_size, H, H, nf, C).permute(0, 4, 3, 1, 2)
            output = F.interpolate(output, scale_factor= 4, mode='trilinear', align_corners=False)
            output = F.avg_pool3d(output, kernel_size=(4,1,1), stride=(4,1,1))
            output = output.view(batch_size,128,nf,40,40).flatten(2).permute(0, 2, 1)
        if self.depth == 2:
            output = output.reshape(batch_size, H * H, nf, C)
            output = output.reshape(batch_size, H, H, nf, C).permute(0, 4, 3, 1, 2)
            output = F.interpolate(output, scale_factor= 2, mode='trilinear', align_corners=False)
            output = F.avg_pool3d(output, kernel_size=(2,1,1), stride=(2,1,1))
            output = output.view(batch_size,320,nf,20,20).flatten(2).permute(0, 2, 1)
        if self.depth == 3:
            output = output.reshape(batch_size, H*H, nf, C)
            output = output.reshape(batch_size, H, H, nf, C).permute(0,4,3,1,2).flatten(2).permute(0, 2, 1)
        return output

class MLLABlock(nn.Module):
    r""" MLLA Block.

    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        drop (float, optional): Dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, input_resolution, num_heads, depth, mlp_ratio=2., qkv_bias=True, drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, **kwargs):
        super().__init__()
        self.dim = dim
        self.inner_attn1 = SS2D(d_model=32, dropout=0, d_state=16)
        self.inner_attn2 = SS2D(d_model=64, dropout=0, d_state=16)
        self.inner_attn3 = SS2D(d_model=160, dropout=0, d_state=16)
        self.inner_attn4 = SS2D(d_model=256, dropout=0, d_state=16)
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.depth = depth
        #self.temattn = SlidingWindowAttention(embed_dim=dim, num_heads=num_heads, window_size=5, depth=self.depth)
        self.cpe1 = nn.Conv3d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = norm_layer(dim)
        self.in_proj = nn.Linear(dim, dim)
        self.act_proj = nn.Linear(dim, dim)
        self.dwc = nn.Conv3d(dim, dim, 3, padding=1, groups=dim)
        self.act = nn.SiLU()
        #self.attn = LinearAttention(dim=dim, input_resolution=input_resolution, num_heads=num_heads, qkv_bias=qkv_bias)
        #self.temattn = SlidingWindowAttention(embed_dim=dim, num_heads=num_heads, window_size=5)
        self.out_proj = nn.Linear(dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.cpe2 = nn.Conv3d(dim, dim, 3, padding=1, groups=dim)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        self.patch_merging = PatchMerging(input_resolution,dim)

    def forward(self, x, depth, nf):
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W * nf, "input feature has wrong size"
        x = x.reshape(B*nf, H, W, C)
        if depth==0:
           x = self.inner_attn1(x,H,W)
        if depth==1:
           x = self.inner_attn2(x, H, W)
        if depth==2:
           x = self.inner_attn3(x, H, W)
        if depth==3:
           x = self.inner_attn4(x, H, W)
        # x = x + self.cpe1(x.reshape(B, nf, H, W, C).permute(0, 4, 1, 2, 3)).flatten(2).permute(0, 2, 1)
        # shortcut = x
        # 
        # x = self.norm1(x)
        # act_res = self.act(self.act_proj(x))
        # x = self.in_proj(x).view(B, nf, H, W, C)
        # x = self.act(self.dwc(x.permute(0, 4, 1, 2, 3)))
        # x = x.permute(0, 2, 3, 4, 1).view(B, L, C)
        # # Linear Attention
        # x = self.attn(x,nf)
        # x = self.out_proj(x * act_res)
        # if depth==3:
        #     xt = self.norm1(shortcut)
        #     xt = xt.reshape(B, nf, H, W, C)
        #     xt = xt.permute(0, 2, 3, 1, 4).reshape(B, H * W, nf, C)
        #     xt = xt.reshape(B, H*W*nf, C)
        #     xt= self.temattn(xt,nf)
        #     x = shortcut + self.drop_path(x) + self.drop_path(xt)
        # if depth==0:
        #    xt = self.patch_merging(shortcut, depth=depth,nf=nf)
        #    xt = self.norm1(xt)
        #    xt = xt.reshape(B, nf, 10, 10, C)
        #    xt = xt.permute(0, 2, 3, 1, 4).reshape(B, 100, nf, C)
        #    xt = xt.reshape(B, 100*nf, C)
        #    xt = self.temattn(xt,nf)
        #    x = shortcut + self.drop_path(x) + self.drop_path(xt)
        # if depth==1:
        #    xt = self.patch_merging(shortcut, depth=depth,nf=nf)
        #    xt = self.norm1(xt)
        #    xt = xt.reshape(B, nf, 10, 10, C)
        #    xt = xt.permute(0, 2, 3, 1, 4).reshape(B, 100, nf, C)
        #    xt = xt.reshape(B, 100*nf, C)
        #    xt = self.temattn(xt,nf)
        #    x = shortcut + self.drop_path(x) + self.drop_path(xt)
        # if depth==2:
        #    xt = self.patch_merging(shortcut, depth=depth,nf=nf)
        #    xt = self.norm1(xt)
        #    xt = xt.reshape(B, nf, 10, 10, C)
        #    xt = xt.permute(0, 2, 3, 1, 4).reshape(B, 100, nf, C)
        #    xt = xt.reshape(B, 100*nf, C)
        #    xt = self.temattn(xt,nf)
        #    x = shortcut + self.drop_path(x) + self.drop_path(xt)
        #
        # x = x + self.cpe2(x.reshape(B, nf, H, W, C).permute(0, 4, 1, 2, 3)).flatten(2).permute(0, 2, 1)
        x = x.reshape(B, nf, H, W, C).to('cpu')
        x = x.reshape(B,nf*H*W,C)
        # FFN
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x

    def extra_repr(self) -> str:
        return f"dim={self.dim}, input_resolution={self.input_resolution}, num_heads={self.num_heads}, " \
               f"mlp_ratio={self.mlp_ratio}"

class PatchMerging(nn.Module):
    r""" Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
    """

    def __init__(self, input_resolution, dim, ratio=2.0):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        in_channels = dim
        out_channels =  dim
        self.conv1 = nn.Sequential(
            ConvLayer(in_channels, int(out_channels * ratio)),
            ConvLayer(int(out_channels * ratio), int(out_channels * ratio)),
            ConvLayer(int(out_channels * ratio), out_channels)
        )
        self.conv2 = nn.Sequential(
            ConvLayer(in_channels, int(out_channels * ratio)),
            ConvLayer(int(out_channels * ratio), out_channels)
        )
        self.conv3 = ConvLayer(in_channels, out_channels)
    def forward(self, x, depth, nf):
        """
        x: B, H*W, C
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W * nf , "input feature has wrong size"
        # assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."
        if depth==0:
           x = self.conv1(x.reshape(B, nf, H, W, C).permute(0, 4, 1, 2, 3)).flatten(2).permute(0, 2, 1)
        if depth ==1:
           x = self.conv2(x.reshape(B, nf, H, W, C).permute(0, 4, 1, 2, 3)).flatten(2).permute(0, 2, 1)
        if depth ==2:
           x = self.conv3(x.reshape(B, nf, H, W, C).permute(0, 4, 1, 2, 3)).flatten(2).permute(0, 2, 1)
        return x

class Stem(nn.Module):
    r""" Stem

    Args:
        img_size (int): Image size.  Default: 224.
        patch_size (int): Patch token size. Default: 4.
        in_chans (int): Number of input image channels. Default: 3.
        embed_dim (int): Number of linear projection output channels. Default: 96.
    """

    def __init__(self, img_size, patch_size=4, in_chans=3, embed_dim=32):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        #self.embed_dim = embed_dim

        self.conv1 = ConvLayer(in_chans, embed_dim // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.conv2 = nn.Sequential(
            ConvLayer(embed_dim // 2, embed_dim // 2, kernel_size=3, stride=1, padding=1, bias=False),
            ConvLayer(embed_dim // 2, embed_dim // 2, kernel_size=3, stride=1, padding=1, bias=False, act_func=None)
        )
        self.conv3 = nn.Sequential(
            ConvLayer(embed_dim // 2, embed_dim * 4, kernel_size=3, stride=2, padding=1, bias=False),
            ConvLayer(embed_dim * 4, embed_dim, kernel_size=1, bias=False, act_func=None)
        )

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.conv1(x)
        x = self.conv2(x) + x
        x = self.conv3(x)
        x = x.flatten(2).transpose(1, 2)
        return x



class LayerNorm(nn.Module):
    r""" LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).
    """
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape, )

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)

            x = self.weight[:, None, None] * x + self.bias[:, None, None]

            return x


class DWConv(nn.Module):
    def __init__(self, dim=320):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv3d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x, nf, H, W):
        B, N, C = x.shape
        x = x.transpose(1, 2).view(B, C, nf, H, W)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)

        return x


class Mlp1(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, nf, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, nf, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x




class MambaLayer(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, mlp_ratio=4, drop=0., drop_path=0., act_layer=nn.GELU,
                  qkv_bias=True, norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.norm1 = nn.LayerNorm(dim)
        # self.mamba = Mamba(
        #         d_model=dim, # Model dimension d_model
        #         d_state=d_state,  # SSM state expansion factor
        #         d_conv=d_conv,    # Local convolution width
        #         expand=expand,    # Block expansion factor
        #         #bimamba_type="v3",
        #         # use_fast_path=False,
        # )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.mlp1 = Mlp1(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # build blocks
        self.MLLABlock = MLLABlock(dim=dim, input_resolution=input_resolution, num_heads=num_heads, depth = depth,
                  mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, drop=drop,
                  drop_path=drop_path if isinstance(drop_path, list) else drop_path, norm_layer=norm_layer)
        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim)
        else:
            self.downsample = None
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        B, C, nf, H, W = x.shape

        #assert C == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
        # x_mamba = x_flat + self.drop_path(self.mamba(self.norm1(x_flat)))
        # x_mamba = x_mamba + self.drop_path(self.mlp(self.norm2(x_mamba), nf, H, W))
        x_mamba = x_flat + self.drop_path(self.MLLABlock(self.norm1(x_flat),self.depth,nf))
        x_mamba = x_mamba + self.drop_path(self.mlp1(self.norm2(x_mamba), nf, H, W))
        out = x_mamba.transpose(-1, -2).reshape(B, C, *img_dims)

        return out



class mamba_block(nn.Module):
    """
    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
        head_init_scale (float): Init scaling value for classifier weights and biases. Default: 1.
    """
    def __init__(self, embed_dim, patches_resolution, backbone, mlp_ratio, dims, num_heads=[2, 4, 8, 16], depths=[1, 1, 1, 1],
                 drop_path_rate=0., layer_scale_init_value=1e-6, out_indices=[0, 1, 2, 3]):
        super().__init__()
        
        self.downsample_layers = backbone.segformer.encoder
        self.con1x1 = nn.Conv3d(in_channels=64, out_channels=128, kernel_size=1, stride=1, padding=0)
        self.con1x3 = nn.Conv3d(in_channels=64, out_channels=320, kernel_size=1, stride=1, padding=0)
        self.con2x3 = nn.Conv3d(in_channels=128, out_channels=320, kernel_size=1, stride=1, padding=0)
        self.pool2d = nn.AvgPool2d(kernel_size=2, stride=2)
        self.pool2d1 = nn.AvgPool2d(kernel_size=4, stride=4)
        self.stages = nn.ModuleList()
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(len(dims)):
            stage = nn.Sequential(
                *[nn.Sequential(
                MambaLayer(dim=dims[i],
                               input_resolution=(patches_resolution[0] // (2 ** i),
                                                 patches_resolution[1] // (2 ** i)),
                               depth=i,
                               num_heads=num_heads[i],
                               mlp_ratio=mlp_ratio, drop_path=dp_rates[i])
                    ) for j in range(depths[i])]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.out_indices = out_indices



    def forward_features(self, x):
        outs = []
        bz, nf, nc, h, w = x.shape
        outs1 = []
        x = x.reshape(bz*nf,x.shape[-3],x.shape[-2],x.shape[-1])

        hs = x

        for idx, x in enumerate(zip(self.downsample_layers.patch_embeddings, self.downsample_layers.block, self.downsample_layers.layer_norm, self.stages)):
            embedding_layer, block_layer, norm_layer, mam_stage = x
            # first, obtain patch embeddings
            # print(hs.shape)
            # if len(outs)==2:
            #     hs = hs + self.pool2d(self.con1x1(outs1[0]).view(-1, 64, 64, 64)).view(bz*nf, 64, 64, 64)
            # if len(outs)==3:
            #     hs = hs + self.pool2d1(self.con1x3(outs1[0]).view(-1, 160, 32, 32)).view(bz*nf, 160, 32, 32) + self.pool2d(self.con2x3(outs1[1]).view(-1, 160, 32, 32)).view(bz*nf, 160, 32, 32)
            hs, height, width = embedding_layer(hs)

            # second, send embeddings through blocks
            for i, blk in enumerate(block_layer):
                layer_outputs = blk(hs, height, width, False)
                hs = layer_outputs[0]

            # third, apply layer norm
            # hs = norm_layer(hs)
            # fourth, optionally reshape back to (batch_size, num_channels, height, width)
            hs = hs.reshape(bz*nf, height, width, -1).permute(0, 3, 1, 2).contiguous()
            hs = hs.reshape(bz,nf,hs.shape[-3],hs.shape[-2],hs.shape[-1]).transpose(1,2)


            # print(x.size())
            hs = mam_stage(hs)
            outs1.append(hs)
            # print(x.shape)
            hs = hs.transpose(1,2)

            hs = hs.reshape(bz*nf,hs.shape[-3],hs.shape[-2],hs.shape[-1])
            #print(hs.shape)
            # print(x_out.shape)

            outs.append(hs)

        return tuple(outs)

    def forward(self, x):

        x = self.forward_features(x)
        return x


class Vivim(nn.Module):
    def __init__(
        self,
        in_chans=3,
        out_chans=1,
        depths=[2, 2, 2, 2],
        feat_size=[32, 64, 160, 256],
        drop_path_rate=0.1,
        layer_scale_init_value=1e-6,
        hidden_size: int = 256,
        norm_name = "instance",
        conv_block: bool = True,
        res_block: bool = True,
        spatial_dims=2,
        with_edge=False,
        img_size=256, patch_size=4,  num_classes=1,
            embed_dim=32,  num_heads=[3, 6, 12, 24],
            mlp_ratio=2., qkv_bias=True, drop_rate=0.,
            norm_layer=nn.LayerNorm, ape=False, use_checkpoint=False, **kwarg
    ) -> None:
        super().__init__()

        self.hidden_size = hidden_size

        self.out_chans = out_chans
        self.depths = depths
        self.drop_path_rate = drop_path_rate
        self.feat_size = feat_size
        self.layer_scale_init_value = layer_scale_init_value
        self.ape = ape
        self.mlp_ratio = mlp_ratio
        self.spatial_dims = spatial_dims
        self.patch_embed = Stem(img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution


        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        backbone = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b0-finetuned-ade-512-512")
        #backbone.segformer.encoder.patch_embeddings[0].proj=nn.Conv2d(in_channels=3,out_channels=32,kernel_size=3,stride=2,padding=1)
        self.decoder = backbone.decode_head
        # self.decoder.classifier = nn.Sequential()

        self.out = nn.Conv2d(256, out_chans, kernel_size=1)
        # self.conv_proj = ProjectionHead(dim_in=hidden_size)
        self.with_edge = with_edge
        if with_edge:
            self.edgeocr_cls_head = nn.Conv2d(
                64, 1, kernel_size=1, stride=1, padding=0,
                bias=True)

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio

        self.encoder = mamba_block(embed_dim=64, patches_resolution=patches_resolution, backbone=backbone, mlp_ratio=mlp_ratio, dims=feat_size,
                              )
        # absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build layers
        self.layers = nn.ModuleList()

        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        self.apply(self._init_weights)


    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


    @torch.jit.ignore
    def no_weight_decay(self):
        return {'absolute_pos_embed'}



    def proj_feat(self, x):
        new_view = [x.size(0)] + self.proj_view_shape
        x = x.view(new_view)
        x = x.permute(self.proj_axes).contiguous()
        return x

    def decode(self, encoder_hidden_states, bz, nf):
    # def forward(self, encoder_hidden_states: torch.FloatTensor) -> torch.Tensor:
        batch_size = encoder_hidden_states[-1].shape[0]

        all_hidden_states = ()
        for encoder_hidden_state, mlp in zip(encoder_hidden_states, self.decoder.linear_c):
            if self.decoder.config.reshape_last_stage is False and encoder_hidden_state.ndim == 3:
                height = width = int(math.sqrt(encoder_hidden_state.shape[-1]))
                encoder_hidden_state = (
                    encoder_hidden_state.reshape(batch_size, height, width, -1).permute(0, 3, 1, 2).contiguous()
                )

            # unify channel dimension
            height, width = encoder_hidden_state.shape[2], encoder_hidden_state.shape[3]
            encoder_hidden_state = mlp(encoder_hidden_state)
            encoder_hidden_state = encoder_hidden_state.permute(0, 2, 1)
            encoder_hidden_state = encoder_hidden_state.reshape(batch_size, -1, height, width)
            # upsample
            encoder_hidden_state = nn.functional.interpolate(
                encoder_hidden_state, size=encoder_hidden_states[0].size()[2:], mode="bilinear", align_corners=False
            )
            all_hidden_states += (encoder_hidden_state,)
        concat_hidden_states = torch.cat(all_hidden_states[::-1], dim=1)
        hidden_states = self.decoder.linear_fuse(concat_hidden_states)
        hidden_states = self.decoder.batch_norm(hidden_states)
        hidden_states = self.decoder.activation(hidden_states)
        hidden_states = self.decoder.dropout(hidden_states)


        logits = self.out(hidden_states)

        l0=self.out(all_hidden_states[0])
        l1=self.out(all_hidden_states[1])
        l2=self.out(all_hidden_states[2])
        l3=self.out(all_hidden_states[3])
        return logits, l0, l1, l2, l3


    def forward(self, x_in):
        bz, nf, nc, h, w = x_in.shape
        outs = self.encoder(x_in)
        logits, l0, l1, l2, l3 = self.decode(outs,bz,nf)
        # print(last_feat.shape)

        # print(logits.shape)
        upsampled_logits = nn.functional.interpolate(
                logits, size=(h,w), mode="bilinear", align_corners=False
            )

        if self.with_edge:
            edge = self.edgeocr_cls_head(outs[0])
            edge = nn.functional.interpolate(
                    edge, size=(h,w), mode="bilinear", align_corners=False
                )
            return upsampled_logits, edge
        else:
            return upsampled_logits
    
if __name__ == "__main__":
    # Generating Sample image
    image_size = (3, 1, 3, 256, 256)
    image = torch.rand(*image_size)

    # Model
    model = Vivim()

    out = model(image)

    flops, params = profile(model, inputs=(image,))

    print("-" * 50)
    print('FLOPs = ' + str(flops / 1000 ** 3) + ' G')
    print('Params = ' + str(params / 1000 ** 2) + ' M')
