import copy
import math
import torch
from torch import nn


# ==================== 0. 前置基础模块（复用前几步写好的零件） ====================
def clones(module, N):
    """深拷贝生成 N 个相互独立的网络层（解决类似 C++ 浅拷贝导致共享内存/权重的问题）"""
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


# ==================== 1. 词嵌入层（TokenEmbedding） ====================
# 【写代码前的核心思考】
# 1. 查表本质：输入序列经分词器映射为 token_id 后，通过形状为 [vocab_size, d_model] 的嵌入表
#    查表转换为 d_model 维词向量。直接使用 nn.Embedding，它内置了索引、初始化和 padding 处理。
# 2. 为什么要指定 padding_idx=0？
#    批量计算时，长短不一的句子需要用 0 补齐成规整张量；指定 padding_idx=0 后，
#    第 0 行向量会固定为全 0 且不参与梯度更新，避免干扰有效语义。
# 3. 为什么要乘以 √d_model（对应原论文缩放要求）？
#    - 位置编码（PE）是正余弦函数，数值在 [-1, 1] 之间波动；词向量与 PE 采用"直接相加"融合，
#      若两者量级相差悬殊，其中一个信息就会被淹没。乘以 √d_model 是为了在控制初始化
#      （如实际训练时配合 Xavier 初始化）的前提下，让词嵌入与 PE 的数值量级处于同一水平。
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, padding_idx=0):
        super().__init__()
        self.d_model = d_model
        self.lut = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)

    def forward(self, x):
        return self.lut(x) * math.sqrt(self.d_model)


# ==================== 2. 正余弦位置编码（PositionalEncoding） ====================
# 【手算验算表（d_model=8, pos=0..3，每两列为一对 sin/cos）】
#   pos |   0       1   |   2       3   |   4       5   |   6       7
#    0  | 0.0000  1.0000| 0.0000  1.0000| 0.0000  1.0000| 0.0000  1.0000
#    1  | 0.8415  0.5403| 0.0998  0.9950| 0.0100  1.0000| 0.0010  1.0000
#    2  | 0.9093 -0.4161| 0.1987  0.9801| 0.0200  0.9998| 0.0020  1.0000
#    3  | 0.1411 -0.9900| 0.2955  0.9553| 0.0300  0.9996| 0.0030  1.0000
#
# 【核心设计思考】
# 1. 为什么 sin 和 cos 交错排列（0::2 与 1::2），而不是前一半全 sin、后一半全 cos？
#    (a) 同一频率下的 (sin, cos) 构成单位圆上的一个二维坐标点，方便通过线性旋转表达相对位置；
#    (b) 代码切片成对维护更简洁，无需额外拆分索引。
# 2. 为什么用 register_buffer 注册 pe？
#    - pe 在训练全程固定不变（不求导、不更新），但需要随模型一起迁移设备（CPU/GPU）和精度。
#    - 反例：forward 中当场算出的临时张量绝不能注册为 buffer，否则每步都会堆积内存。
# 3. 两个隐蔽工程坑：
#    - persistent=False：不把 pe 写入权重文件（state_dict）。否则训练时 max_len=512、推理加载时
#      设为 max_len=1024，PyTorch 会因两张 pe 表形状不一致而加载报错。
#    - self.pe[:, :x.size(1)]：前提是张量布局为 [batch, seq_len, d_model]（序列长度在 dim=1）。
#      部分早期论文代码采用 [seq_len, batch, d_model]，若误用 x.size(1) 会错取成 batch 大小且不报错！
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)  # (L, 1)
        # 用 exp + log 计算 10000^(-2i/d_model)，数学等价且数值更稳定
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))                 # (D/2,)

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)  # 偶数维放 sin
        pe[:, 1::2] = torch.cos(pos * div)  # 奇数维放 cos

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ==================== 3. 编码器堆与解码器堆（Encoder & Decoder） ====================
# 零件与堆叠的关系：EncoderLayer / DecoderLayer 定义单层计算规则，Encoder / Decoder 负责堆叠 N 层。
#
# 【思考：为什么 Encoder.forward 只传 1 个 mask，而 Decoder.forward 要传 src_mask 和 tgt_mask？】
#   因为 Encoder 只有自注意力层，只需一种掩码；
#   而 Decoder 内部同时包含"带因果掩码的自注意力"和"交叉注意力"两个入口，需要两套不同的掩码。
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


# ==================== 4. 整机组装（EncoderDecoder & make_model） ====================
# 【核心设计思考】
# 1. 为什么除了 src_embed 还要单独准备 tgt_embed？
#    在自回归推理阶段，每生成一个词，都需要先通过 tgt_embed 转成词向量并注入位置信息，
#    才能送入 Decoder 与 Encoder 输出的 memory 做交叉注意力交互。
# 2. 为什么 make_model 里要用 copy.deepcopy（c(...)）复制这么多份？
#    Encoder 与 Decoder 各层承担不同的语义提取功能；若共用同一份对象引用，不同位置的梯度会互相覆盖，
#    引发严重的特征干扰与遗忘。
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

    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        nn.Sequential(TokenEmbedding(src_vocab, d_model), c(pos)),
        nn.Sequential(TokenEmbedding(tgt_vocab, d_model), c(pos)),
    )
    return model


# ==================== 5. 分步验收与整机四项总验收 ====================
if __name__ == "__main__":
    torch.manual_seed(0)

    # --- 分步验收 1：PositionalEncoding 性质 ---
    pe_mod = PositionalEncoding(8, dropout=0.0, max_len=4)
    y = pe_mod(torch.zeros(2, 4, 8))
    assert torch.allclose(y[0], y[1])                  # PE 与 batch 样本无关
    assert not pe_mod.pe.requires_grad                 # PE 不参与梯度更新
    assert torch.allclose(pe_mod.pe[0].norm(dim=-1), torch.full((4,), 2.0))  # 每行范数均为 √(8/2)=2.0

    # --- 整机总验收（缩放 / 位置敏感性 / 参数独立性 / 梯度通断） ---
    model = make_model(20, 20)
    model.eval()

    # A. 缩放量级检验
    emb = model.src_embed[0]
    with torch.no_grad():
        print("A. 缩放 -> raw std:", round(emb.lut(torch.arange(20)).std().item(), 3),
              "| scaled std:", round(emb(torch.arange(20)).std().item(), 3),
              "| pe norm:", round(model.src_embed[1].pe[0, 0].norm().item(), 3))

    # B. 位置编码生效检验：同一个 token 放在不同位置，输出必须不同
    same = torch.full((1, 5), 7)
    with torch.no_grad():
        h = model.encoder(model.src_embed(same), torch.ones(1, 1, 1, 5).bool())
    assert not torch.allclose(h[0, 0], h[0, 1]), "相同词在不同位置的输出不应相同"
    print("B. 位置 -> pos0 == pos1 ?", torch.allclose(h[0, 0], h[0, 1]))

    # C. 深拷贝参数独立性检验
    ps = list(model.parameters())
    assert len({id(p) for p in ps}) == len(ps)
    assert len({p.data_ptr() for p in ps}) == len(ps)
    assert model.encoder.layers[0].self_attn is not model.decoder.layers[0].self_attn
    print("C. 独立 -> 所有层参数对象与内存地址均独立")

    # D. 梯度回传与 PAD 冻结检验
    model.train()
    src = torch.randint(1, 20, (2, 5))
    src[0, -2:] = 0  # 故意加入 PAD=0
    tgt = torch.randint(1, 20, (2, 4))
    out = model(src, tgt, torch.ones(2, 1, 1, 5).bool(), torch.ones(2, 1, 4, 4).bool())
    out.pow(2).mean().backward()

    pad_grad = model.src_embed[0].lut.weight.grad[0].abs().sum().item()
    assert pad_grad == 0.0, f"PAD 行梯度应为 0，实际为 {pad_grad}"
    for i, layer in enumerate(model.decoder.layers):
        assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in layer.parameters()), f"第 {i} 层没梯度"
    print(f"D. 梯度 -> PAD 行梯度为 {pad_grad}，所有层梯度回传正常！")