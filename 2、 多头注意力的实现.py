import math
import torch
from torch import nn

# ==================== 0. 核心概念推导（写代码前的思考） ====================
# 1. 复习缩放因子 √d_k：为什么取 Q 的最后一维，而不是 K^T 的最后一维？
#    以单头示例 Q=(2, 3, 4), K=(2, 3, 4) 为例：K^T 形状为 (2, 4, 3)，Q @ K^T 结果为 (2, 3, 3)。
#    缩放的目的是消除"单个词向量维度过大"导致的点积方差膨胀——每个词用 4 维表示，
#    所以开根号的是特征维度 d_k = 4（即 Q.size(-1)），而不是序列长度 3。
#
# 2. 为什么单头注意力没写线性层，多头注意力却要写 4 个线性层？
#    第 1 步写缩放点积时，假设输入的 Q, K, V 已经是投影后的结果；
#    而完整的多头注意力模块需要自己创建投影层（3 个分别生成 Q, K, V，1 个用于多头拼接后的特征融合）。
#
# 3. 超参数经验（d_model 与 h）：
#    - 论文原版配置：d_model = 512, h = 8（每头维度 d_k = 64），表达能力强但训练开销大。
#    - 单卡实验配置：常用 d_model = 64, h = 8（每头维度 d_k = 8），方便快速跑通验证。


# ==================== 1. 缩放点积注意力（封装为函数） ====================
# 由于多头注意力要对 h 个头同时计算注意力，必须把第 1 步的逻辑封装成独立函数。
def attention(query, key, value, mask=None, dropout=None):
    """
    缩放点积注意力
    输入 q, k, v 形状: [batch, h, seq, d_k]
    输出 out 形状:     [batch, h, seq, d_k]
    输出 attn 形状:    [batch, h, seq_q, seq_k]
    """
    d_k = query.size(-1)

    # 1. 计算缩放点积分数
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    # 2. 掩码（可选）：手写底层实现时，需手动把 mask==0 的位置填为极小值 -1e9
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)

    # 3. 沿最后一维（k 维度）归一化，得到注意力权重
    attn = torch.softmax(scores, dim=-1)

    # 4. 随机失活（可选）
    if dropout is not None:
        attn = dropout(attn)

    # 5. 对 V 加权求和（注意：返回值包含加权结果 out 和注意力权重矩阵 attn 两项）
    out = torch.matmul(attn, value)
    return out, attn


# ==================== 2. 多头注意力机制（MultiHeadAttention） ====================
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h, dropout=0.1):
        super().__init__()
        # 防御性检查：确保 d_model 能被头数 h 均分
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h

        # 创建 4 个输入输出均为 (d_model, d_model) 的线性层：
        # linears[0..2] 分别用于投影 Q, K, V；linears[3] 用于融合拼接后的多头输出
        self.linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, query, key, value, mask=None):
        nbatches = query.size(0)
        q_len = query.size(1)
        k_len = key.size(1)
        v_len = value.size(1)

        # --- 步骤 1：线性投影 + 拆分为多头 ---
        # 目标形状变换：[batch, seq, d_model] -> [batch, seq, h, d_k] -> [batch, h, seq, d_k]
        #
        # 【关键思考：为什么要把 h 和 seq 转置（transpose(1, 2)）？】
        # 1. PyTorch 矩阵乘法只作用于最后两个维度（标准二维矩阵的 行 × 列）。
        # 2. 注意力的本质是计算"词与词的相关性"，只有排成 [seq, d_k] @ [d_k, seq]，
        #    结果才是 [seq, seq]；如果不转置，就会变成特征维度之间的乘法，背离设计目标。
        q = self.linears[0](query).view(nbatches, q_len, self.h, self.d_k).transpose(1, 2)
        k = self.linears[1](key).view(nbatches, k_len, self.h, self.d_k).transpose(1, 2)
        v = self.linears[2](value).view(nbatches, v_len, self.h, self.d_k).transpose(1, 2)
        print(f"拆分多头后 -> q: {q.shape}, k: {k.shape}, v: {v.shape}")

        # --- 步骤 2：多头并行计算缩放点积注意力 ---
        x, attn = attention(q, k, v, mask=mask, dropout=self.dropout)

        # --- 步骤 3：拼接多头（逆操作） + 最后一个线性层融合 ---
        # 1. 先转置回 [batch, q_len, h, d_k]
        # 2. transpose 只改变步长索引，内存变得不连续；view 要求内存连续，因此必须先调 x.contiguous()
        # 3. 拼回 [batch, q_len, d_model]（即 h * d_k = 512）
        x = x.transpose(1, 2).contiguous().view(nbatches, q_len, self.h * self.d_k)

        # 4. 过最后一个带参数的线性层，跨头整合特征（输入 512 -> 输出 512）
        x = self.linears[3](x)
        print(f"融合输出后 -> x: {x.shape}")

        return x, attn


# ==================== 3. 架构设计复盘（为什么这样写？） ====================
# 1. 为什么"拼接多头"没有写在 __init__ 里，而是写在 forward 里？
#    因为 PyTorch 中 __init__ 只注册"有参数"（如 Linear）或"有状态"（如 Dropout）的层；
#    transpose + contiguous + view 属于无参数、无状态的纯张量形状变换，直接写在 forward 中。
#
# 2. 为什么最后一个线性层的输入还是 512？
#    数据流是：先经过无参数的 view 完成拼接（8 * 64 -> 512），再送入有参数的 linears[3](512, 512)
#    进行线性混合，让不同注意力头学到的信息彼此交互。
#
# 3. 工程可读性对比：
#    《Annotated Transformer》用 nn.ModuleList([nn.Linear(...) for _ in range(4)]) 写法紧凑；
#    若追求更高可读性，也可显式命名为 self.w_q, self.w_k, self.w_v, self.w_o（功能完全等价）。


# ==================== 4. 运行验证（参数量与形状检查） ====================
if __name__ == "__main__":
    mha = MultiHeadAttention(d_model=512, h=8)
    print(f"MHA 总参数量: {sum(p.numel() for p in mha.parameters())}")  # 4 * (512*512 + 512) = 1,050,624

    dummy_x = torch.randn(2, 3, 512)  # [batch=2, seq_len=3, d_model=512]
    out, attn = mha(dummy_x, dummy_x, dummy_x)