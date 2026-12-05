import copy
import math
import torch
from torch import nn


# ==================== 0. 前置基础模块（复用前几步零件，确保本文件可独立运行） ====================
def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def attention(query, key, value, mask=None, dropout=None):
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
        self.attn = None

    def forward(self, query, key, value, mask=None):
        nbatches = query.size(0)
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
    def __init__(self, size, dropout):
        super().__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return self.norm(x + self.dropout(sublayer(x)))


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


class DecoderLayer(nn.Module):
    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clones(SublayerConnection(size, dropout), 3)

    def forward(self, x, memory, src_mask, tgt_mask):
        m = memory
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        return self.sublayer[2](x, self.feed_forward)


class Encoder(nn.Module):
    def __init__(self, layer, N):
        super().__init__()
        self.layers = clones(layer, N)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return x


class Decoder(nn.Module):
    def __init__(self, layer, N):
        super().__init__()
        self.layers = clones(layer, N)

    def forward(self, x, memory, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return x


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, padding_idx=0):
        super().__init__()
        self.d_model = d_model
        self.lut = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed

    def forward(self, src, tgt, src_mask, tgt_mask):
        memory = self.encoder(self.src_embed(src), src_mask)
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)


def make_model(src_vocab, tgt_vocab, N=3, d_model=8, d_ff=32, h=2, dropout=0.0):
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model, dropout)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    pos = PositionalEncoding(d_model, dropout, max_len=64)
    return EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        nn.Sequential(TokenEmbedding(src_vocab, d_model), c(pos)),
        nn.Sequential(TokenEmbedding(tgt_vocab, d_model), c(pos)),
    )


# ==================== 1. 核心概念对齐：特殊符号、数据类型与 PAD 的三重角色 ====================
# 【本模块定位】
#   暂不写完整训练循环，只聚焦"造 Batch -> 右移对齐 -> 构造双掩码 -> Generator 映射 -> 算 Loss 与反向传播"。
#   验收标准：Batch 能前向、能反向传播，初始 Loss 量级约为 ln(V)，且 PAD 不参与计算。
#
# 【1. 特殊符号与自回归右移逻辑】
#   - PAD = 0：填充符，把长短不一的句子补齐成规整张量。
#   - BOS = 1：起始符，Decoder 自回归生成第 1 个词时没有上文，必须靠 BOS 触发启动。
#   - EOS = 2：结束符，标记句子结束，也是推理阶段循环终止的信号。
#   - 为什么必须右padding + 右移一位？
#     右移按位置切片，BOS 必须固定留在索引 0；训练时一次 forward 并行算出所有位置预测：
#       输入 Decoder (tgt = tgt[:, :-1]):   [BOS]  [10]   [11]   [EOS]
#       预测目标答案 (tgt_y = tgt[:, 1:]):    10     11    EOS   (丢弃)
#
# 【2. 数据类型避坑】
#   - Embedding 查表要求 token_id 必须是 int64（torch.long）。
#   - 常见翻车点：列表里混入小数（torch.tensor([1, 2, 3.])）、从 NumPy 默认 float64 数组转换、或整数溢出。
#
# 【3. PAD = 0 在全流程中的三重角色（值相同，职责不同）】
#   (1) 数据层：短句末尾补 0（如 [5, 6, 7, 0, 0]）；
#   (2) 嵌入层：TokenEmbedding(..., padding_idx=0) 让第 0 行初始化全 0，且反向传播梯度恒为 0；
#   (3) 掩码与损失层：注意力 mask 屏蔽 0 位置 + CrossEntropyLoss(ignore_index=0) 跳过 0 位置算损失。
#
# 【4. 为什么 MHA 必须确认 4 维 mask？】
#   - 注意力分数 scores 形状为 (B, h, Lq, Lk)，PyTorch 从右向左广播，所以 mask 必须扩成 4 维：
#     src_mask: (B, 1, 1, Ls)，tgt_mask: (B, 1, Lt, Lt)，防止维度错位导致静默广播出错。
PAD, BOS, EOS = 0, 1, 2
V = 20


# ==================== 2. 因果掩码与 Batch 封装 ====================
def subsequent_mask(size):
    """
    构造下三角因果掩码：位置 i 只能看到 <= i 的历史位置。
    说明：torch.ones 默认生成浮点张量，转为 .bool() 既省内存，又方便后续与 pad_ok 做 & 位运算。
    """
    return torch.tril(torch.ones(size, size, dtype=torch.bool))


class Batch:
    """
    统合数据准备的三个核心动作：
      原始数据 (src, tgt)
         ├── ① 切配对：tgt = tgt[:, :-1]（带 BOS 输入），tgt_y = tgt[:, 1:]（预测目标）
         ├── ② 画约束：src_mask（仅屏蔽 PAD），tgt_mask（屏蔽 PAD 且屏蔽未来词）
         └── ③ 数个数：ntokens = 有效目标词总数，作分母消除不同 batch 长度带来的 Loss 波动
    """
    def __init__(self, src, tgt=None, pad=PAD):
        self.src = src
        self.src_mask = (src != pad)[:, None, None, :]        # (B, 1, 1, Ls)

        if tgt is not None:
            self.tgt = tgt[:, :-1]                            # 解码器输入（含 BOS，去末位）
            self.tgt_y = tgt[:, 1:]                           # 监督标签（去 BOS，含 EOS）
            self.tgt_mask = self.make_std_mask(self.tgt, pad) # (B, 1, Lt, Lt)
            self.ntokens = (self.tgt_y != pad).sum()          # 统计非 PAD 目标词数（含 EOS）

    @staticmethod
    def make_std_mask(tgt, pad):
        """
        为什么用 `&`（逻辑与）而不是 `|`（逻辑或）？
        作为被查询的 Key，必须同时满足"是真实词（非 PAD）"且"不在未来（下三角）"才允许被看到：
          是真词？ | 不在未来？ | 最终可见？
            True   |    True    |   True
            True   |    False   |   False
            False  |    True    |   False
            False  |    False   |   False
        """
        L = tgt.size(-1)
        pad_ok = (tgt != pad)[:, None, None, :]  # (B, 1, 1, Lt)
        causal = subsequent_mask(L)[None, None]  # (1, 1, Lt, Lt)
        return pad_ok & causal


# ==================== 3. 输出投影层（Generator） ====================
# 【核心设计思考】
#   1. 职责：通过线性层将 Decoder 输出的 d_model 维向量映射为词表大小 V 的打分（logits）。
#   2. 为什么这里不写 softmax？
#      因为 PyTorch 的 nn.CrossEntropyLoss 内部已经封装了 log_softmax + NLLLoss；
#      如果 Generator 里再做一次 softmax，就会变成"双重 softmax"，破坏梯度与概率分布。
class Generator(nn.Module):
    def __init__(self, d_model, vocab):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        return self.proj(x)


# ==================== 4. 完整验收测试（手造 Batch + 前向/反向 + 五项总验收） ====================
if __name__ == "__main__":
    # --- 1. 手造长短不一的 toy batch，验证右移与双掩码 ---
    src = torch.tensor([[5, 6, 7, 0, 0],
                        [8, 9, 0, 0, 0]])
    tgt = torch.tensor([[BOS, 10, 11, EOS, PAD],
                        [BOS, 12, EOS, PAD, PAD]])

    b = Batch(src, tgt, pad=PAD)
    assert torch.equal(b.tgt, tgt[:, :-1])
    assert torch.equal(b.tgt_y, tgt[:, 1:])
    assert b.src_mask.shape == (2, 1, 1, 5)
    assert b.tgt_mask.shape == (2, 1, 4, 4)
    assert b.ntokens.item() == (b.tgt_y != PAD).sum().item() == 5

    # 第 2 条样本（索引 1）的 b.tgt 为 [BOS, 12, EOS, PAD]，最后一列是 PAD，应全为 False
    assert not b.tgt_mask[1, ..., 3].any(), "样本 1 的 PAD 列应当完全不可见"
    print("Batch 形状与掩码检查通过 -> ntokens:", b.ntokens.item())
    print("样本 1 的 tgt_mask:\n", b.tgt_mask[1, 0].int())

    # --- 2. 整机前向 + Loss 特性 + 反向传播与参数更新验收 ---
    torch.manual_seed(0)
    d_model = 8
    model = make_model(V, V, N=3, d_model=d_model, d_ff=32, h=2, dropout=0.0)
    gen = Generator(d_model, V)

    # 将 generator 挂到 model 上，确保 optimizer 能同时更新主干与输出头参数
    model.generator = gen
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 交叉熵要求输入拉平为 2D logits (B*Lt, V) 与 1D 标签 (B*Lt,)
    # reduction="sum" 配合除以 b.ntokens，与默认 reduction="mean" 在有效词上完全等价
    crit_sum = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")

    out = model(b.src, b.tgt, b.src_mask, b.tgt_mask)
    logits = model.generator(out)
    y = b.tgt_y.reshape(-1)
    loss = crit_sum(logits.reshape(-1, V), y) / b.ntokens

    # 验算 A：随机初始化下，模型输出接近均匀分布，初始交叉熵应接近 ln(V)
    assert abs(loss.item() - math.log(V)) < 0.4, f"初始 loss 偏离 ln(V): {loss.item()}"

    # 验算 B：PAD 扰动不变性——把 y == PAD 位置的 logits 改得极度离谱，loss 必须纹丝不动
    bad_logits = logits.reshape(-1, V).clone()
    bad_logits[y == PAD] = -100.0
    loss_bad = crit_sum(bad_logits, y) / b.ntokens
    assert torch.allclose(loss, loss_bad), "PAD 位置泄露进了损失计算！"

    # 验算 C：反向传播与梯度检查
    opt.zero_grad()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters()), "存在参数未获得有效梯度"
    assert model.src_embed[0].lut.weight.grad[PAD].abs().sum() == 0, "PAD 行嵌入梯度不为 0"
    opt.step()

    print(f"Stage 6 全部验收通过！初始 loss = {loss.item():.4f}（理论参考 ln({V}) = {math.log(V):.4f}）")