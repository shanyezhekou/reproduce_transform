# 这里要思考的问题是：为何要这样拆解论文的复现？
#
# 下面由两个视角看模型的架构是怎么拆解的，虽然说是复现论文的顺序，但实际是模型架构的实现方式：
#
# 1、数据流实现方式。
#
#   按照真实的数据流，推出零件分别是啥？  比如  batch -> mask -> emn ->PE 等。
#
# 但是按照数据流的顺序逐步的进行书写文件，有一个问题： 我们理论上不能进行端到端的测试。
#  原因很简单，就是你都没有写完，怎么从token_id跑到 loss？
#
# 但是我们也有对应的解决方法[毕竟之前说了，是理论上进行不了端到端]：
#  1.1）、我们进行开始动工第一天，我们可以先写一个零件，剩下的用空壳进行替代。
#
#  1.2）、另一种方法，就是之前的模块拆解的顺序进行[从底层进行拆解]，不追求完美的跑完端到端，而是跑完的最小集成。
#  最后加上:给一个假的张量，然后进行out = layer(x,mask)， 后再补一句 out.sum().backward()。    最后再跑最小过拟合+贪心。[这个就相当于端到端了]
#
#
# [这里先埋下一个伏笔，这里其实蕴含着单一零件测试的盲区，得靠端到端进行测试]。
#
#     这里接上伏笔，这里补充一下单测的盲区：
#
#     1、多语义共享， 就比如之前的PAD，有在batch之中用的，有当padding掩码的， 还有用来禁止梯度计算的。 避免忘记改了一处，其它忘记改的情况。
#
#     2、零件对，但是顺序错。
#
#     3、比如参数传反了，比如tgt_Mask和src_mask反了。
#
#     4、梯度断了等。
#
#       等等。
#
# 顺着之前的盲区，也来看看端到端的盲区，必须靠单测弥补的：
#
# 1、 公式错误。
#
# 2、形状/广播错误。
#
# 3、PAD/mask边界错误。   #其对应的修改方法包括但是不限于; 将目标位置修改，看看结构变不变。
#
#    思考： 为何盲测发现不了？
#
#    答： 神经网络有很强的补偿能力，就算出现错一个，也能靠类似硬背来压低loss。
#
# 下面对transform之中的部件进行一下单测手段的汇总：
#
# Transformer 全零件 × 三类错误的单测对照表零件
# 1. 公式错误（怎么验）2. 形状 / 语义错误（怎么验）3. PAD / 边界错误（怎么验）
# Batch / Mask手算小尺寸下三角矩阵，subsequent_mask(3) 逐元素核对      断言 src_mask 为 (B,1,1,Ls)、tgt_mask 为 (B,1,Lt,Lt) 且 dtype==bool；    断言 tgt 与 tgt_y 恰好错开 1 位喂入两行长度不同、PAD 位置不同的脏数据，断言两行 mask 不相等、ntokens 小于总元素数、无整行全
#
#
# FalseTokenEmbedding检查是否乘了 sqrt(d_model)（对比 lut(x) 与输出范数比例）输入 (B, L)       断言输出 (B, L, d_model)；vocab_size 与词表对齐输入含 PAD=0，   断言第 0 行输出全 0，反向传播后 lut.weight.grad[0] 全为 0    PositionalEncoding手算第 0、1 位置的 sin/cos 闭式解做 allclose（防 * 写成 - 这类公式错）输入 (B, L, d_model) 输出同形状；验证同一位置在不同样本间 PE 相同边界长度：L=1 和 L=max_len 都能正常切片不越界；验证 pe 在 buffers 里而非 parameters（不参与梯度更新）
#
# attention构造 Q=K 的全 0/单位矩阵，验证 attn 每行和为 1、缩放因子 1/sqrt(d_k) 生效   强制断言 mask.dim()==4 及 4 个维度可合法广播；验证 Lq != Lk（模拟 cross-attn）时输出形状为 (B, h, Lq, d_k)用上面的扰动不变性测试（改 PAD 位为 999.0 输出不变）；测试全 False 行是否触发保护断言MultiHeadedAttentionh=1 时与单头计算对比；检查切头再拼头 transpose + contiguous + view 不错乱通道重点测 Cross-Attention 场景（query 长度 Lt，key/value 长度 Ls，且 Lt != Ls），抓出把 seq_len 混用的 bugd_model % h != 0 触发断言；dropout=0 时两次前向结果完全一致
#
# PositionwiseFeedForward核对 w_1 -> relu -> dropout -> w_2，输入负值经 ReLU 归零输入 (B, L, d_model) 输出同形状位置独立性测试：改第 0 个 token 的向量，断言第 1 个 token 的输出完全不变（证明 FFN 没有跨时间步串味）LayerNorm令 gamma=1, beta=0，验证输出沿最后一维均值接近 0、方差接近 1断言只在最后一维（dim=-1）归一化，而非跨 batch 或跨序列常数输入测试：输入全为同一常数（方差为 0），验证加 eps 后不出现 NaNSublayerConnection令 sublayer = lambda x: torch.zeros_like(x)，验证残差通路 norm(x) 正常输入输出形状一致dropout=0 时结果确定；验证梯度能同时流过残差直连分支和 sublayer 分支
#
# EncoderLayer / DecoderLayer验残差堆叠后的数值不发散Decoder 必测：src_mask 长度 Ls、tgt_mask 长度 Lt（故意令 Ls != Lt），立刻抓出 src_mask 和 tgt_mask 传反或传错参数的 bug因果泄露测试（Decoder 专属）：修改 tgt 最后一个词，断言前面所有位置的输出纹丝不动（证明未来信息没泄露）
#
# Generator + Loss随机初始化下，初始交叉熵 loss 接近 ln(V)logits 形状 (B, Lt, V) 与 tgt_y 展平后对齐把 tgt_y 的某一位改成 PAD，断言该位置不计入 loss（改对应 logits 的值，loss 纹丝不动）
# 
#
#
# 最后：还有一些端到端/单测都赚不到的错误，这种就得靠真实的训练进行抓了 ， 比如看：loss等。
#
# 这种错误有：
#
# 泛化失效、深层数值稳定、显存泄漏、批量推理 bug  等