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

from __future__ import annotations

from collections.abc import Sequence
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
        super(SlidingWindowAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = embed_dim // num_heads  # 每个头的维度
        self.depth = depth
        assert self.head_dim * num_heads == embed_dim

        # 线性投影层
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.o_proj = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x, nf):
        batch_size, seq_len, _ = x.shape
        H = int((seq_len / nf) ** 0.5)

        Q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)  # [b, h, seq, d]
        K = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        tensor_list = []

        attn_scores = torch.full((batch_size, self.num_heads, nf, nf), float("-inf"), device=x.device)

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
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        output = self.o_proj(output)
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
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.depth = depth
        self.cpe1 = nn.Conv3d(dim, dim, 3, padding=1, groups=dim)
        self.norm1 = norm_layer(dim)
        self.in_proj = nn.Linear(dim, dim)
        self.act_proj = nn.Linear(dim, dim)
        self.dwc = nn.Conv3d(dim, dim, 3, padding=1, groups=dim)
        self.act = nn.SiLU()
        self.attn = LinearAttention(dim=dim, input_resolution=input_resolution, num_heads=num_heads, qkv_bias=qkv_bias)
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

        x = x + self.cpe1(x.reshape(B, nf, H, W, C).permute(0, 4, 1, 2, 3)).flatten(2).permute(0, 2, 1)
        shortcut = x

        x = self.norm1(x)
        act_res = self.act(self.act_proj(x))
        x1 = self.in_proj(x).view(B, nf, H, W, C)
        x1 = self.act(self.dwc(x1.permute(0, 4, 1, 2, 3)))
        x1 = x1.permute(0, 2, 3, 4, 1).view(B, L, C)
        x1 = self.attn(x1,nf)
        x = self.out_proj(x1 * act_res)
        x = shortcut+self.drop_path(x)
        x = x + self.cpe2(x.reshape(B, nf, H, W, C).permute(0, 4, 1, 2, 3)).flatten(2).permute(0, 2, 1)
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

        assert C == self.dim
        n_tokens = x.shape[2:].numel()
        img_dims = x.shape[2:]
        x_flat = x.reshape(B, C, n_tokens).transpose(-1, -2)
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
    def __init__(self, embed_dim, patches_resolution, backbone, mlp_ratio, dims, num_heads=[2, 4, 8, 16], depths=[2, 1, 1, 1],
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
            hs, height, width = embedding_layer(hs)

            for i, blk in enumerate(block_layer):
                layer_outputs = blk(hs, height, width, False)
                hs = layer_outputs[0]
            hs = hs.reshape(bz*nf, height, width, -1).permute(0, 3, 1, 2).contiguous()
            hs = hs.reshape(bz,nf,hs.shape[-3],hs.shape[-2],hs.shape[-1]).transpose(1,2)
            hs = mam_stage(hs)
            outs1.append(hs)
            hs = hs.transpose(1,2)

            hs = hs.reshape(bz*nf,hs.shape[-3],hs.shape[-2],hs.shape[-1])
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
        feat_size=[64, 128, 320, 512],
        drop_path_rate=0.1,
        layer_scale_init_value=1e-6,
        hidden_size: int = 768,
        norm_name = "instance",
        conv_block: bool = True,
        res_block: bool = True,
        spatial_dims=2,
        with_edge=False,
        img_size=512, patch_size=4,  num_classes=1,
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

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        backbone = SegformerForSemanticSegmentation.from_pretrained("segformer-b1-finetuned-ade-512-512")
        self.decoder = backbone.decode_head

        self.out = nn.Conv2d(256, out_chans, kernel_size=1)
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
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule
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
        batch_size = encoder_hidden_states[-1].shape[0]

        all_hidden_states = ()
        for encoder_hidden_state, mlp in zip(encoder_hidden_states, self.decoder.linear_c):
            if self.decoder.config.reshape_last_stage is False and encoder_hidden_state.ndim == 3:
                height = width = int(math.sqrt(encoder_hidden_state.shape[-1]))
                encoder_hidden_state = (
                    encoder_hidden_state.reshape(batch_size, height, width, -1).permute(0, 3, 1, 2).contiguous()
                )

            height, width = encoder_hidden_state.shape[2], encoder_hidden_state.shape[3]
            encoder_hidden_state = mlp(encoder_hidden_state)
            encoder_hidden_state = encoder_hidden_state.permute(0, 2, 1)
            encoder_hidden_state = encoder_hidden_state.reshape(batch_size, -1, height, width)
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
        return logits#, l0, l1, l2, l3

    def forward(self, x_in):
        bz, nf, nc, h, w = x_in.shape
        outs = self.encoder(x_in)
        logits = self.decode(outs,bz,nf)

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
            return upsampled_logits#, l0, l1, l2
    
if __name__ == "__main__":
    image_size = (3, 5, 3, 480, 480)
    image = torch.rand(*image_size)

    model = Vivim()

    out = model(image)
    print(out.size())

