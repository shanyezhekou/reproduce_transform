import torch
from torch import nn


# ==================== 1. 前馈神经网络（PositionwiseFeedForward） ====================
# 【写代码前的核心思考】
# 1. 结构与维度变化：d_model = 512 -> d_ff = 2048 -> d_model = 512，共需 2 个 nn.Linear：
#    - 第 1 层（升维 512 -> 2048）：提供更宽的非线性变换空间，同时增加模型参数量与拟合能力。
#      * 为什么必须加 ReLU？若没有非线性激活函数，多层线性变换在数学上会坍缩成单层线性映射，
#        损失曲面过于简单，无法拟合复杂规律；多个分段线性的 ReLU 组合后才能逼近复杂曲面。
#    - 第 2 层（降维 2048 -> 512）：
#      (a) 为了与后续残差连接对齐：out = x + FNN(x) 是逐元素矩阵加法，维度必须一致；
#      (b) 下一个多头注意力层（MHA）期望接收的输入维度同样是 d_model。
#
# 2. 为什么 Dropout 放在两层之间（隐藏层）？
#    - 防止"神经元共适应"：每个神经元执行 `激活函数(Σ(输入_i × 权重_i) + 偏置)`，经过海量步数优化后，
#      部分神经元可能过度依赖少数几个特定神经元的输出；中间隐藏层维度最宽（2048），
#      在此处随机失活能强迫每个神经元独立提取鲁棒特征，打破过度依赖。
class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 数据流（从内往外看）：升维 -> ReLU 非线性 -> Dropout 正则 -> 降维
        # 注：若追求更直观的从上往下阅读顺序，也可等价封装为：
        # nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
        return self.w_2(self.dropout(self.w_1(x).relu()))


# ==================== 2. 层归一化（LayerNorm） ====================
# 【写代码前的核心思考】
# 1. 沿哪一维归一化？沿着最后一个特征维度（dim=-1，即对每个词各自的 d_model 维向量做归一化）。
# 2. 为什么加 keepdim=True？mean/var 默认会压缩掉求平均的那一维，导致后续 `x - mean` 无法对齐广播。
# 3. 为什么设 unbiased=False？我们需要的是当前词向量本身的有偏方差（总体方差），而非用样本去估计总体。
# 4. 为什么要加可学习的 gamma 和 beta？
#    纯粹的零均值、单位方差标准化过于死板，可能抹掉某些特征原本的有效尺度；
#    引入可学习的缩放系数 gamma 和偏置 beta，让网络有能力在需要时还原分布。
class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        y = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * y + self.beta


# ==================== 3. 残差连接与规范化（SublayerConnection） ====================
# 【写代码前的核心思考】
# 1. 为什么 MHA 里面做过一次 softmax 归一化，外面还要再套一层 LayerNorm？
#    - 注意力里的 softmax 归一化的是"词与词之间的注意力权重（概率分布）"，而不是特征向量本身；
#    - 编码器/解码器内部有多个子层（MHA、FNN），每个子层输出后都必须经过"残差连接 + Dropout + LayerNorm"
#      （原论文采用 Post-Norm 结构），才能保证深层网络前向数值与反向梯度的稳定。
# 2. sublayer 参数的设计本质：
#    这是一个复用残差逻辑的"通用外壳"——把具体的子层运算（MHA 或 FNN）当作函数传进来，
#    避免在 EncoderLayer / DecoderLayer 中重复写多遍 `norm(x + dropout(...))`。
class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super().__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return self.norm(x + self.dropout(sublayer(x)))


# ==================== 4. 模块检验：局部检查 + 数学性质"证伪" ====================
# 检验单个神经网络模块的两条主线：
# 1. 局部细节检验：检查输入输出形状、总参数量是否与公式预期一致（验 __init__ 有没有写漏层）。
# 2. 整体性质"证伪"：从数学定义反推一个"如果代码写错就一定会露馅"的扰动测试——
#    - PositionwiseFeedForward 的数学本质是"逐位置（Position-wise）独立变换"，词与词之间互不干扰。
#    - 证伪设计：只修改第 1 个词的向量，第 0 个和第 2 个词的输出必须纹丝不动；若跟着变了，说明跨位置串味了。
if __name__ == "__main__":
    ff = PositionwiseFeedForward(d_model=512, d_ff=2048, dropout=0.1)

    # 1. 参数量检验：(512*2048 + 2048) + (2048*512 + 512) = 2,099,712
    print(f"FNN 总参数量: {sum(p.numel() for p in ff.parameters())}")

    # 2. 逐位置独立性证伪测试（测试前切 eval() 关闭随机 Dropout，排除随机掩码干扰）
    ff.eval()
    x = torch.randn(1, 3, 512)
    out1 = ff(x)

    x2 = x.clone()
    x2[0, 1, :] = torch.randn(512)  # 仅修改位置 1 的词向量
    out2 = ff(x2)

    assert torch.allclose(out1[0, 0], out2[0, 0]), "位置 0 不应受位置 1 影响"
    assert torch.allclose(out1[0, 2], out2[0, 2]), "位置 2 不应受位置 1 影响"
    assert not torch.allclose(out1[0, 1], out2[0, 1]), "位置 1 自身输出应当改变"
    print("FNN 逐位置独立性证伪测试通过！")