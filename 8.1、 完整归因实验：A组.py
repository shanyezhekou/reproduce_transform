# 这个模块接上第8个模块，我们开始进行完整的归因实验：
#  这个是进行A组的完整实验：
'''
这里将之前的分散的模块进行整合整合起开：


下面是截取部分代码思路：

总思路：

 按照数据流向：

mask 应当在最前面， 接着就是attn -> MHA ->FNN， 残差的书写 -> encoderlayer 和decoderlayer的书写->
其实是嵌入层，  接着是PE ，[这里的一个点：之前在进行最小完备测试的时候，在PE编码的时候，进行了层的堆叠，
但是正确堆叠的位置应该是，书写完毕完整的层之后进行堆叠。]
 -> 进行层的堆叠->  gen的书写。  最后在进行loss的计算。

还有一个点进行提醒： 在进行书写PE那个模块的时候，是分开写的，并没有进行封装。
在实际上的训练代码之中，我们应当进行封装。


'''

# 下面是完整的代码：
import math, copy
import torch
from torch import nn

PAD, BOS, EOS = 0, 1, 2
V = 12


# ==================== 数据 ====================
def subsequent_mask(size):
    return torch.tril(torch.ones(size, size, dtype=torch.bool))


class Batch:
    def __init__(self, src, tgt=None, pad=PAD):
        self.src = src
        self.src_mask = (src != pad)[:, None, None, :]  # (B,1,1,Ls)
        if tgt is not None:
            self.tgt = tgt[:, :-1]
            self.tgt_y = tgt[:, 1:]
            self.tgt_mask = self.make_std_mask(self.tgt, pad)  # (B,1,Lt,Lt)
            self.ntokens = (self.tgt_y != pad).sum()

    @staticmethod
    def make_std_mask(tgt, pad):
        L = tgt.size(-1)
        pad_ok = (tgt != pad)[:, None, None, :]
        causal = subsequent_mask(L)[None, None]
        return pad_ok & causal


# ==================== 缩放点积注意力 ====================
def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
    p_attn = torch.softmax(scores, dim=-1)
    if dropout is not None:
        p_attn = dropout(p_attn)
    return torch.matmul(p_attn, value), p_attn


class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super().__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.dropout = nn.Dropout(dropout)
        self.attn = None

    def _split(self, x, lin):
        B, L, _ = x.size()
        return lin(x).view(B, L, self.h, self.d_k).transpose(1, 2)  # (B,h,L,d_k)

    def forward(self, query, key, value, mask=None):
        q = self._split(query, self.linears[0])
        k = self._split(key, self.linears[1])
        v = self._split(value, self.linears[2])

        x, self.attn = attention(q, k, v, mask=mask, dropout=self.dropout)

        B = x.size(0)
        x = x.transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        return self.linears[3](x)


# ==================== FFN / LN / 子层 ====================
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


# ==================== Encoder / Decoder 层 ====================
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


def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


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


# ==================== 嵌入 / PE ====================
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
        # 修复处：此处将原本误写的减号 "-" 改回了乘号 "*"
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)

        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


# ==================== 组装 ====================
class EncoderDecoder(nn.Module):
    def __init__(self, encoder, decoder, src_embed, tgt_embed):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask, tgt_mask):
        return self.decode(self.encode(src, src_mask), src_mask, tgt, tgt_mask)


class Generator(nn.Module):
    def __init__(self, d_model, vocab):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab)

    def forward(self, x):
        return self.proj(x)


def make_model(src_vocab, tgt_vocab, N=2, d_model=32, d_ff=64, h=4,
               dropout=0.0, max_len=64):
    c = copy.deepcopy
    attn = MultiHeadedAttention(h, d_model, dropout)
    ff = PositionwiseFeedForward(d_model, d_ff, dropout)
    pos = PositionalEncoding(d_model, dropout, max_len)

    model = EncoderDecoder(
        Encoder(EncoderLayer(d_model, c(attn), c(ff), dropout), N),
        Decoder(DecoderLayer(d_model, c(attn), c(attn), c(ff), dropout), N),
        nn.Sequential(TokenEmbedding(src_vocab, d_model), c(pos)),
        nn.Sequential(TokenEmbedding(tgt_vocab, d_model), c(pos)),
    )
    model.generator = Generator(d_model, tgt_vocab)
    return model


# ==================== 基准初始化与防呆断言 ====================
torch.manual_seed(7)

src = torch.randint(3, V, (8, 4))
tgt = torch.cat([torch.full((8, 1), BOS), src, torch.full((8, 1), EOS)], dim=1)

b = Batch(src, tgt)
model = make_model(V, V, N=2, d_model=32, d_ff=64, h=4, dropout=0.0)

# 1. 验证 PE 公式正确性
assert torch.isclose(model.src_embed[1].pe[0, 1, 0], torch.tensor(math.sin(1.0)), atol=1e-5), "PE 公式错误"
# 2. 验证带 PAD 的脏数据下各样本 mask 独立
_bd = Batch(torch.tensor([[5, 6, 0], [7, 0, 0]]))
assert not torch.equal(_bd.src_mask[0], _bd.src_mask[1]), "src_mask 发生 batch 广播错误"

# ==================== 训练 ====================
crit = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
opt = torch.optim.Adam(model.parameters(), lr=1e-3)


def token_acc(logits, y, pad=PAD):
    pred = logits.argmax(-1)
    keep = y != pad
    return (pred[keep] == y[keep]).float().mean().item()


for step in range(1, 401):
    model.train()
    opt.zero_grad()
    out = model(b.src, b.tgt, b.src_mask, b.tgt_mask)
    logits = model.generator(out)
    loss = crit(logits.reshape(-1, V), b.tgt_y.reshape(-1)) / b.ntokens
    loss.backward()
    opt.step()

    if step % 100 == 0:
        print(f"step {step:3d}  loss {loss.item():.6f}  acc {token_acc(logits.detach(), b.tgt_y):.3f}")


# ==================== 贪心解码 ====================
@torch.no_grad()
def greedy_decode(model, src, src_mask, max_len, start=BOS, end=EOS):
    model.eval()
    memory = model.encode(src, src_mask)
    ys = torch.full((1, 1), start, dtype=torch.long, device=src.device)

    for _ in range(max_len - 1):
        tgt_mask = subsequent_mask(ys.size(1)).to(src.device)[None, None]
        out = model.decode(memory, src_mask, ys, tgt_mask)
        logits = model.generator(out[:, -1])
        nxt = logits.argmax(dim=-1, keepdim=True)
        ys = torch.cat([ys, nxt], dim=1)
        if nxt.item() == end:
            break
    return ys


ok = 0
for i in range(8):
    pred = greedy_decode(model, b.src[i:i + 1], b.src_mask[i:i + 1], max_len=tgt.size(1))
    same = pred[0].tolist() == tgt[i].tolist()
    ok += int(same)
    print(i, pred[0].tolist(), tgt[i].tolist(), same)

print(f"8 条全对: {ok}/8")

'''
训练数据：
step 100  loss 0.066803  acc 1.000
step 200  loss 0.019356  acc 1.000
step 300  loss 0.009858  acc 1.000
step 400  loss 0.006065  acc 1.000
0 [1, 3, 7, 10, 5, 2] [1, 3, 7, 10, 5, 2] True
1 [1, 7, 9, 11, 8, 2] [1, 7, 9, 11, 8, 2] True
2 [1, 7, 11, 10, 4, 2] [1, 7, 11, 10, 4, 2] True
3 [1, 11, 9, 5, 7, 2] [1, 11, 9, 5, 7, 2] True
4 [1, 3, 4, 6, 9, 2] [1, 3, 4, 6, 9, 2] True
5 [1, 6, 7, 8, 3, 2] [1, 6, 7, 8, 3, 2] True
6 [1, 10, 5, 5, 4, 2] [1, 10, 5, 5, 4, 2] True
7 [1, 9, 8, 3, 4, 2] [1, 9, 8, 3, 4, 2] True
8 条全对: 8/8


'''