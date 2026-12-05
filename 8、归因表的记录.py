import math
import torch
from torch import nn
import torch.nn.functional as F


# ==================== 0. 第八步总览与冻结基线（Group A） ====================
# 【本模块定位】
#   第 7 步验证了模型结构的最低学习能力（8 条 copy 玩具数据过拟合 + 8/8 自回归解码）。
#   第 8 步不换真实数据集，而是逐步叠加真实训练配方（Label Smoothing、Noam 学习率调度），
#   在完全相同的基线条件下做对照归因，为第 9 步真实大规模训练排错积累"诊断基准"。
#
# 【两个重要预期提醒】
#   1. Warmup 在 8 条玩具数据上几乎看不出优势：它是为大规模深层训练早期稳定梯度准备的，
#      而当前 8 条数据不到 400 步就已经收敛。
#   2. 加入 Label Smoothing 后，训练集 loss 必然高于基线且下不去：
#      标签平滑本质是防过拟合的正则化手段，数据本就极少时还强迫模型"保持谦虚"，
#      loss 会存在一个理论下界——因此不能再把"loss 压到 0"当作 B 组的通过标准。
#
# 【冻结基线（Group A 对照表）——后续 B / C / D 组除测试变量外其余条件严格不变】
#   项      | 值
#   --------|-------------------------------------------------------
#   seed    | 7
#   数据    | 8 条 copy 任务，src 长度 4（V=12, PAD=0, BOS=1, EOS=2）
#   结构    | N=2, d_model=32, h=4, d_ff=64, Post-Norm
#   dropout | 0.0
#   loss    | CrossEntropyLoss(ignore_index=0, reduction="sum") / ntokens
#   lr      | 常数 1e-3
#   steps   | 400
#   结果    | loss ≈ 0.00x，acc = 1.000，贪心解码 8/8 全对


# ==================== 1. 标签平滑（LabelSmoothing） ====================
# 【原理：为什么用软标签替代 One-Hot？】
#   1. One-Hot 的隐患：正确类标 1、其余类全标 0，交叉熵会逼迫模型把正确类 logit 推向无穷大、
#      完全无视其他类别的相似性，极易导致"死记硬背训练集"或受错误标注误导。
#   2. 标签平滑的做法：引入平滑系数 ε（原论文取 0.1），将目标分布软化为：
#      - 正确类别：1 - ε（confidence = 0.9）
#      - 其余非 PAD 类别：均分剩余概率 ε / (V - 2)（减去正确类与 PAD 类共 2 个位置）
#      - PAD 类别：0.0（填充符永远不作为预测目标）
#
# 【手算验算示例（V=5, padding_idx=0, target=3, ε=0.1）】
#   - 初始非 PAD 类别均分：0.1 / (5 - 2) = 0.0333
#   - 正确类（索引 3）：0.9000
#   - PAD 列（索引 0）：0.0000
#   - 目标分布 q = [0.0000, 0.0333, 0.0333, 0.9000, 0.0333]（行和 = 1.0）
class LabelSmoothing(nn.Module):
    """
    封装为 nn.Module 的原因：统一管理超参数（vocab_size, padding_idx, smoothing），
    并与 Generator / 损失函数接口保持一致。
    """
    def __init__(self, vocab_size, padding_idx, smoothing=0.1):
        super().__init__()
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing                 # 正确类别的目标置信度 (1 - ε)
        self.criterion = nn.KLDivLoss(reduction="sum")    # 求和后由外部统一除以 ntokens，保证与 A 组可比
        self.true_dist = None                             # 缓存最近一次构造的目标分布 q，便于检查

    def forward(self, logits, target):
        """
        logits: (N, V) 展平后的原始打分（未经过 softmax），其中 N = B * L
        target: (N,)   展平后的真实词 id
        """
        assert logits.size(1) == self.vocab_size
        # KLDivLoss 要求输入为对数概率（log-probabilities）
        log_probs = F.log_softmax(logits, dim=-1)

        # q 是构造出来的监督目标分布，不含可训练参数，必须在计算图外生成
        with torch.no_grad():
            q = torch.full_like(logits, self.smoothing / (self.vocab_size - 2))
            q.scatter_(1, target.unsqueeze(1), self.confidence)  # 在正确类列填入 1 - ε
            q[:, self.padding_idx] = 0.0                         # 清理 PAD 列：PAD 永不为目标
            q[target == self.padding_idx] = 0.0                  # 清理 PAD 行：短句补齐位置不计入损失
            self.true_dist = q

        # 注意：return 必须在 with torch.no_grad() 外部，否则 loss 会丢失梯度计算图！
        return self.criterion(log_probs, q)


# ==================== 2. Noam 学习率调度器（Warmup + 逆平方根衰减） ====================
# 【核心设计思考】
#   1. 为什么用 Noam 而不是余弦退火（Cosine Annealing）？
#      余弦退火必须预先绑定固定的总步数 T_max；而 Noam 只依赖当前步数与 warmup，
#      支持无固定终点的持续训练/微调，同时忠实复现原论文设置。
#   2. 公式与拐点证明：
#        lr(step) = factor * d_model^(-0.5) * min(step^(-0.5), step * warmup^(-1.5))
#      令两项相等：step^(-0.5) = step * warmup^(-1.5)  =>  step^1.5 = warmup^1.5  =>  step = warmup。
#      - 当 step < warmup：线性上升（爬坡预热，防止初始大梯度震荡）
#      - 当 step = warmup：达到学习率峰值
#      - 当 step > warmup：按 step^(-0.5) 缓慢衰减
#      （注意：step 必须从 1 开始计数，step=0 会导致 0^(-0.5) 除零溢出）
#   3. 为什么 NoamOpt 不继承 nn.Module？
#      判断依据：(1) 无可训练参数或 buffer；(2) 不参与前向传播与反向求导计算图，仅是优化器包装器。
class NoamOpt:
    def __init__(self, model_size, factor, warmup, optimizer):
        self.optimizer = optimizer
        self._step = 0
        self.warmup = warmup
        self.factor = factor
        self.model_size = model_size
        self._rate = 0.0

    def rate(self, step=None):
        if step is None:
            step = self._step
        return self.factor * (
            self.model_size ** -0.5 * min(step ** -0.5, step * self.warmup ** -1.5)
        )

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self):
        self._step += 1
        rate = self.rate()
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        self._rate = rate
        self.optimizer.step()


# ==================== 3. 独立单元测试（闭式解验算 + 学习率曲线验证） ====================
if __name__ == "__main__":
    # --- 验证 1：LabelSmoothing 闭式解验算（均匀 logits 场景） ---
    # 原理：当 logits 全为 0 时，softmax 输出均匀分布 [0.2, 0.2, 0.2, 0.2, 0.2]，log_probs 全为 -ln(5)。
    #       此时 KL 散度有精确闭式解：2 条有效样本总和 = 2 * [0.9*ln(0.9) + 0.1*ln(0.1/3) + ln(5)] ≈ 2.3490。
    # 排错对照：
    #   - 若算出 ≈ 3.43：说明 PAD 行（target=0）没有清零，多算了一行；
    #   - 若算出 ≈ 1.174：说明漏算了一行。
    crit_test = LabelSmoothing(vocab_size=5, padding_idx=0, smoothing=0.1)
    logits_uniform = torch.zeros(3, 5, requires_grad=True)
    target_test = torch.tensor([3, 4, 0])
    loss_test = crit_test(logits_uniform, target_test)

    expected_dist = torch.tensor([
        [0.0000, 0.1 / 3, 0.1 / 3, 0.9000, 0.1 / 3],
        [0.0000, 0.1 / 3, 0.1 / 3, 0.1 / 3, 0.9000],
        [0.0000, 0.0000,  0.0000,  0.0000, 0.0000],
    ])
    assert torch.allclose(crit_test.true_dist, expected_dist, atol=1e-5), "目标分布 q 构造有误"
    assert abs(loss_test.item() - 2.348987) < 1e-4, f"KL 闭式解不符: {loss_test.item()}"

    # 检验梯度是否正常回传（防 return 误缩进到 no_grad 内部）
    loss_test.backward()
    assert logits_uniform.grad is not None, "LabelSmoothing 丢失梯度图！"
    print("验证 1 通过 -> true_dist:\n", crit_test.true_dist)
    print(f"验证 1 通过 -> 均匀 logits 下 KL loss = {loss_test.item():.4f}（闭式解 2.3490）")

    # --- 验证 2：统一 sum / ntokens 接口兼容性检查（A 组 vs B 组对齐） ---
    # B 组实验现象预期：
    #   - loss 明显高于 A 组（存在平滑下界），但 token_acc 仍为 1.000、贪心解码 8/8 仍全对
    #   - 原因：平滑后正确类目标概率仍占 0.9（远高于其余类的 0.01），argmax 预测类别不变
    PAD, V = 0, 12
    crit_ce = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")
    crit_ls = LabelSmoothing(V, padding_idx=PAD, smoothing=0.1)

    mock_logits = torch.randn(8, V)
    mock_y = torch.tensor([3, 4, 5, 2, 6, 7, 2, PAD])
    ntokens = (mock_y != PAD).sum()

    loss_a = crit_ce(mock_logits, mock_y) / ntokens
    loss_b = crit_ls(mock_logits, mock_y) / ntokens
    print(f"验证 2 通过 -> 接口对齐正常 | A组 CE loss: {loss_a.item():.4f}, B组 LS loss: {loss_b.item():.4f}")

    # --- 验证 3：NoamOpt 学习率曲线与峰值位置验算（warmup=4000, d_model=512） ---
    dummy_param = torch.nn.Parameter(torch.zeros(1))
    dummy_opt = torch.optim.Adam([dummy_param], lr=0)
    noam = NoamOpt(model_size=512, factor=1.0, warmup=4000, optimizer=dummy_opt)

    print("\n--- Noam 学习率采样点 ---")
    for s in [1, 10, 100, 1000, 4000, 10000, 40000]:
        print(f"step {s:6d} -> lr = {noam.rate(s):.3e}")

    rates = [noam.rate(s) for s in range(1, 20001)]
    peak_step = rates.index(max(rates)) + 1
    assert peak_step == 4000, f"预期峰值步数 4000，实际为 {peak_step}"

    # 验证连续调用 step() 不会报错
    noam.step()
    noam.step()
    print(f"验证 3 通过 -> 学习率峰值 {max(rates):.3e}，准确出现在第 {peak_step} 步！")