import copy
import math
import torch
from torch import nn


# ==================== 0. 基础依赖模块（复用前几步写好的零件） ====================
def clones(module, N):
    """深拷贝生成 N 个相互独立的网络层（各自拥有独立的可训练参数）"""
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def attention(query, key, value, mask=None, dropout=None):
    """缩放点积注意力：q, k, v 形状为 [batch, h, seq, d_k]"""
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    attn = torch.softmax(scores, dim=-1)
    if dropout is not None:
        attn = dropout(attn)
    return torch.matmul(attn, value), attn


class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super().__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.dropout = nn.Dropout(p=dropout)
        self.attn = None  # 缓存注意力权重供后续可视化检查，forward 只返回张量 x

    def forward(self, query, key, value, mask=None):
        nbatches = query.size(0)
        # 注意：交叉注意力中 query 与 key/value 序列长度不同，必须分开记录
        q_len, k_len, v_len = query.size(1), key.size(1), value.size(1)

        q = self.linears[0](query).view(nbatches, q_len, self.h, self.d_k).transpose(1, 2)
        k = self.linears[1](key).view(nbatches, k_len, self.h, self.d_k).transpose(1, 2)
        v = self.linears[2](value).view(nbatches, v_len, self.h, self.d_k).transpose(1, 2)

        x, self.attn = attention(q, k, v, mask=mask, dropout=self.dropout)

        x = x.transpose(1, 2).contiguous().view(nbatches, q_len, self.h * self.d_k)
        return self.linears[3](x)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_2(self.dropout(self.w_1(x).relu()))


class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta


class SublayerConnection(nn.Module):
    """Post-Norm 残差连接外壳：norm(x + dropout(sublayer(x)))"""
    def __init__(self, size, dropout):
        super().__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return self.norm(x + self.dropout(sublayer(x)))


# ==================== 1. 编码器单层（EncoderLayer） ====================
# 【核心结构：三明治结构】
#   子层 0：Self-Attention + 残差连接 + LayerNorm
#   子层 1：Feed-Forward   + 残差连接 + LayerNorm
#
# 【思考：为什么必须用 clones(..., 2) 创建两个 SublayerConnection？】
#   虽然两处残差连接的"计算逻辑外壳"相同，但每个 SublayerConnection 内部都带有
#   可学习的 LayerNorm 参数（gamma 和 beta）。前后两个子层需要各自独立的归一化参数，
#   因此必须深拷贝成两个独立实例，不能共享同一个对象。
class EncoderLayer(nn.Module):
    def __init__(self, size, self_attn, feed_forward, dropout):
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 2)

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        return self.sublayer[1](x, self.feed_forward)


# ==================== 2. 解码器单层（DecoderLayer） ====================
# 【快速复习：Encoder 与 Decoder 的掩码与数据流差异】
#   1. Encoder：无论训练还是推理，拿到的都是完整的源序列，因此只需 padding 掩码（src_mask）。
#   2. Decoder：采用自回归范式——
#      - 训练阶段：输入完整目标序列，通过"下三角因果掩码 + padding 掩码"（tgt_mask）配合教师强制并行训练；
#      - 推理阶段：逐词生成，并通过交叉注意力（src_attn）查询 Encoder 编码好的历史表征（memory）。
#
# 【核心结构：3 个子层】
#   子层 0：带因果掩码的 Self-Attention（Q, K, V 全来自解码器自身 x，使用 tgt_mask）
#   子层 1：Cross-Attention（Q 来自解码器 x，K 和 V 来自编码器输出 memory，使用 src_mask）
#   子层 2：前馈网络 Feed-Forward
class DecoderLayer(nn.Module):
    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super().__init__()
        self.size = size
        self.self_attn = self_attn  # 掩码自注意力
        self.src_attn = src_attn    # 编码器-解码器交叉注意力
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        m = memory
        # 1. 自注意力：Q=K=V=x；因为 SublayerConnection 只接受单参数函数 sublayer(x)，
        #    所以用 lambda 匿名函数把额外的 tgt_mask 提前绑定进去
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))

        # 2. 交叉注意力：由解码器当前状态 x 发起查询（Q），去匹配编码器记忆 m 中的键值对（K, V）
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))

        # 3. FFN：只接收单个输入 x，没有 Q/K/V 和 mask 参数，直接传入函数对象即可，无需 lambda
        return self.sublayer[2](x, self.feed_forward)


# ==================== 3. 模块验证：形状对齐 + 因果掩码"证伪"测试 ====================
if __name__ == "__main__":
    d_model = 8
    self_attn = MultiHeadedAttention(h=2, d_model=d_model, dropout=0.0)
    src_attn = MultiHeadedAttention(h=2, d_model=d_model, dropout=0.0)
    ff = PositionwiseFeedForward(d_model, 4 * d_model, dropout=0.0)
    dec_layer = DecoderLayer(d_model, self_attn, src_attn, ff, dropout=0.0)

    # --- 验证 1：交叉注意力不等长形状检验（Decoder 长度 4 vs Encoder 长度 6） ---
    x = torch.randn(2, 4, d_model)
    memory = torch.randn(2, 6, d_model)
    src_mask = torch.ones(2, 1, 1, 6, dtype=torch.bool)
    tgt_mask = torch.ones(2, 1, 4, 4, dtype=torch.bool)

    out = dec_layer(x, memory, src_mask, tgt_mask)
    assert out.shape == (2, 4, 8), f"预期形状 (2, 4, 8)，实际得到 {out.shape}"
    print(f"验证 1 通过 -> DecoderLayer 输出形状: {out.shape}")

    # --- 验证 2：因果掩码（Causal Mask）防未来信息泄露"证伪"测试 ---
    # 原理：位置 0, 1, 2 只能看到自己及之前的词，绝不能受到未来位置 3, 4 的影响
    torch.manual_seed(0)
    x = torch.randn(1, 5, d_model)
    memory = torch.randn(1, 6, d_model)
    src_mask = torch.ones(1, 1, 1, 6, dtype=torch.bool)

    causal = torch.tril(torch.ones(5, 5, dtype=torch.bool))  # 下三角 True，上三角 False
    tgt_mask = causal.unsqueeze(0).unsqueeze(0)              # [1, 1, 5, 5]

    out1 = dec_layer(x, memory, src_mask, tgt_mask)

    # 故意大幅篡改未来位置 3、4 的输入，保持位置 0、1、2 不变
    x2 = x.clone()
    x2[0, 3, :] = torch.randn(d_model) * 10
    x2[0, 4, :] = torch.randn(d_model) * 10
    out2 = dec_layer(x2, memory, src_mask, tgt_mask)

    assert torch.allclose(out1[0, :3], out2[0, :3], atol=1e-6), "未来信息泄露：位置 0~2 受到了位置 3~4 的影响！"
    assert not torch.allclose(out1[0, 3], out2[0, 3], atol=1e-6), "位置 3 能看到自己，输入改变后输出应当变化！"
    print("验证 2 通过 -> 因果掩码严格隔离了未来信息！")