import copy
import math
import torch
from torch import nn


# ==================== 0. 前置基础模块（复用前几步写好的全部零件） ====================
def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


def subsequent_mask(size):
    return torch.tril(torch.ones(size, size, dtype=torch.bool))


class Batch:
    def __init__(self, src, tgt=None, pad=0):
        self.src = src
        self.src_mask = (src != pad)[:, None, None, :]
        if tgt is not None:
            self.tgt = tgt[:, :-1]
            self.tgt_y = tgt[:, 1:]
            self.tgt_mask = self.make_std_mask(self.tgt, pad)
            self.ntokens = (self.tgt_y != pad).sum()

    @staticmethod
    def make_std_mask(tgt, pad):
        L = tgt.size(-1)
        pad_ok = (tgt != pad)[:, None, None, :]
        causal = subsequent_mask(L)[None, None]
        return pad_ok & causal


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


def make_model(src_vocab, tgt_vocab, N=2, d_model=32, d_ff=64, h=4, dropout=0.0):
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


# ==================== 1. 核心目标与验收诊断指南 ====================
# 【本模块定位】
#   不碰真实数据集、不加学习率预热（Warmup），只用 8 条手造复制任务检验整机闭环。
#   两个硬性通关标准：
#     1. 能够过拟合（训练 loss 压到 0 附近，token 准确率达到 1.000）；
#     2. 能够自回归生成（利用贪心解码，独立预测全对全部 8/8 条样本）。
#
# 【核心思考】
#   1. 过拟合明明是坏事，为什么这里拿它当验收标准？
#      - 过拟合是泛化的第一道门槛：它证明模型"最起码能学"，且梯度确实流到了每一个参数。
#      - 当前只有 8 条训练集（无验证集），只要训练 loss 压到接近 0，就说明前向/反向链路全通。
#   2. 为什么过了"过拟合"，还必须再测"自回归解码"？
#      - 训练阶段（Teacher Forcing）：在给定"真实历史词"的条件下预测下一个词；
#      - 推理阶段（Autoregressive）：在给定"模型自己上一步生成的词"的条件下预测下一个词。
#      - 两者初始条件不同，背下训练集不代表自回归闭环一定能走通。
#
# 【训练现象诊断速查表】
#   现象                          | 常见病因                 | 排查方向
#   ------------------------------|--------------------------|----------------------------------------------
#   loss 卡在 ln(V) 不动          | 梯度断链 / 模型没学到    | gen 进优化器了吗？mask 全挡住了？lr 是 0 吗？
#   (V=20 时约 3.0，V=12 时约 2.48)|                          |
#   loss 降到 1.x 停住            | 容量或结构缺陷           | 层数、维度、位置编码、attention 接线
#   loss ≈ 0，但解码输出乱码      | 分布不一致 / 解码逻辑错  | 查 greedy_decode 拼接、EOS 停止或 mask 维度
#   loss ≈ 0，且解码 8/8 全对     | 整机架构与闭环彻底跑通   | 可以进入第 8 步归因实验


# ==================== 2. 构造固定玩具训练集与模型初始化 ====================
torch.manual_seed(7)

V, PAD, BOS, EOS = 12, 0, 1, 2
src = torch.randint(3, V, (8, 4))  # 8 条样本，每条 4 个词（id 范围 3..11）
tgt = torch.cat([
    torch.full((8, 1), BOS),
    src,
    torch.full((8, 1), EOS)
], dim=1)                          # 复制任务：目标序列 = [BOS] + src + [EOS]

id2ch = {PAD: "_", BOS: "<s>", EOS: "</s>"}
id2ch.update({i: chr(ord("a") + i - 3) for i in range(3, V)})
print("样本 0 源序列:", [id2ch[i] for i in src[0].tolist()])
print("样本 0 目标序列:", [id2ch[i] for i in tgt[0].tolist()])

model = make_model(V, V, N=2, d_model=32, d_ff=64, h=4, dropout=0.0)

# 【关键注意点】必须先挂载 generator，再创建优化器！
# 优化器在初始化时读取 model.parameters() 生成参数列表；若先建优化器再挂 generator，
# 输出投影层的权重将永远不会被更新，loss 会死死卡在 ln(V) 附近。
model.generator = Generator(model.src_embed[0].d_model, V)

opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-9)
crit = nn.CrossEntropyLoss(ignore_index=PAD)


# ==================== 3. 单步训练与有效位置准确率（Teacher Forcing） ====================
def token_acc(logits, y, pad=PAD):
    """
    计算非 PAD 位置的预测准确率：
      y    = [[10, 11, 0], [12, 0, 0]]
      pred = [[10,  9, 5], [12, 3, 7]]
      keep = [[ T,  T, F], [ T, F, F]]  -> y[keep] 按布尔索引抽取并展平为 1D，过滤掉 PAD
    """
    pred = logits.argmax(-1)
    keep = y != pad
    return (pred[keep] == y[keep]).float().mean().item()


def train_step(model, crit, opt, b):
    model.train()
    opt.zero_grad()
    out = model(b.src, b.tgt, b.src_mask, b.tgt_mask)
    logits = model.generator(out)
    loss = crit(logits.reshape(-1, V), b.tgt_y.reshape(-1))
    loss.backward()
    opt.step()
    # logits.detach() 切断梯度追踪，仅用于统计监控指标
    return loss.item(), token_acc(logits.detach(), b.tgt_y)


# ==================== 4. 贪心自回归解码（Greedy Decode） ====================
# 【逐行设计解析】
#   1. 为什么先执行一次 encode，且放在 for 循环外面？
#      Decoder 交叉注意力需要编码器输出 memory；在生成同一句话的过程中，源序列 src 恒定不变，
#      把 encode 放在循环外只算一次，避免每生成一个词就重复编码整句源文本。
#   2. ys 是什么？为什么初始化时必须指定 dtype=torch.long 和 device=src.device？
#      ys 是模型自回归生成的前缀序列（从 [BOS] 开始）。Embedding 只接受 int64（torch.long），
#      且 PyTorch 不会自动对齐设备，若 src 在 GPU 上而 ys 默认在 CPU 上会直接报错。
#   3. 为什么 mask 要加 [None, None]？
#      subsequent_mask(ys.size(1)) 是 2D 张量 (L, L)，加 [None, None] 扩为 (1, 1, L, L)，
#      才能与注意力分数 (B, h, Lq, Lk) 正确广播。
#   4. 为什么调 model.decode(...) 而不直接调 model(...)？
#      调用 model(...) 会重新跑一遍 encoder，而直接调用 decode 可以复用外部算好的 memory。
@torch.no_grad()
def greedy_decode(model, src, src_mask, max_len, start=BOS, end=EOS):
    model.eval()
    memory = model.encode(src, src_mask)
    ys = torch.full((1, 1), start, dtype=torch.long, device=src.device)

    for _ in range(max_len - 1):
        tgt_mask = subsequent_mask(ys.size(1)).to(src.device)[None, None]
        out = model.decode(memory, src_mask, ys, tgt_mask)
        logits = model.generator(out[:, -1])  # 只取最后一个时间步的打分预测下一个词
        nxt = logits.argmax(dim=-1, keepdim=True)
        ys = torch.cat([ys, nxt], dim=1)
        if nxt.item() == end:
            break
    return ys


# ==================== 5. 完整训练与双标准总验收 ====================
if __name__ == "__main__":
    b = Batch(src, tgt, pad=PAD)

    # 1. 训练 400 步（注：若训练中出现 loss 震荡或 NaN，可优先调小学习率 lr）
    for step in range(1, 401):
        loss, acc = train_step(model, crit, opt, b)
        if step == 1 or step % 50 == 0:
            print(f"step {step:4d} | loss {loss:.4f} | acc {acc:.3f}")

    # 2. 验收标准一：检查训练集是否成功过拟合（loss -> 0，acc -> 1.0）
    model.eval()
    with torch.no_grad():
        logits = model.generator(model(b.src, b.tgt, b.src_mask, b.tgt_mask))
        final_loss = crit(logits.reshape(-1, V), b.tgt_y.reshape(-1)).item()
        pred = logits.argmax(-1)
        correct = (pred == b.tgt_y)[b.tgt_y != PAD]

    print("\n--- 验收标准一：过拟合检查 ---")
    print(f"final loss : {final_loss:.6f}")
    print(f"final acc  : {correct.float().mean().item():.3f}")
    assert bool(correct.all()), "未达到 100% 过拟合，请检查梯度或训练步数"

    # 3. 验收标准二：逐条自回归贪心解码，验证 8/8 全对
    print("\n--- 验收标准二：自回归贪心解码 ---")
    ok = 0
    for i in range(8):
        bi = Batch(src[i:i + 1], pad=PAD)
        ys = greedy_decode(model, bi.src, bi.src_mask, max_len=tgt.size(1))
        match = ys[0].tolist() == tgt[i].tolist()
        ok += int(match)
        print(f"样本 {i}: {'OK ' if match else 'BAD'}  {[id2ch[t] for t in ys[0].tolist()]}")

    print(f"\n自回归总通过率: {ok}/8")
    assert ok == 8, f"自回归解码未全对（{ok}/8），存在暴露偏差或解码逻辑问题"