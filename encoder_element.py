"""
注意力计算 / 多头注意力 / 前馈全连接层 / 层规范化.

修正说明见 README.md:
    1. 删除无意义 import: from torchgen import model / numpy.ma.core.size
    2. from Transformer_text import * 改为显式 import(依赖关系不变)
    3. 统一参数名: embed_dim/head -> d_model/num_heads, dropout -> dropout_p
    4. 统一变量名: x -> hidden_states, result -> xxx_output, p_attn -> attention_weights,
       a/b -> scale/bias, N -> num_copies, pe -> positional_encoding
    5. 修正 forward 里给 self.batch_size 赋值的问题(改为局部变量)
    6. 修正 __main__ 里调用了不存在的测试函数的问题
"""

import copy
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from input import test_PositionalEncoding

# 支持中文
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 掩码填充值: 注意力分数中被遮挡位置的取值(一个非常小的数)
MASK_FILL_VALUE = -1e9


# 统一掩码: 把不同形状的掩码规整成 bool 的"可见性(keep)掩码"
# 约定: 1/True 表示可见, 0/False 表示需要遮挡
# 支持: [seq_len, seq_len] / [batch_size, seq_len, seq_len] / 4 维形状
def normalize_mask(mask):
    """
    函数功能: 规整掩码的形状与类型.
    :param mask: 掩码张量
    :return: bool 掩码, 形状可广播到 [batch_size, num_heads, seq_len, seq_len]
    """
    if mask.dim() == 2:
        mask = mask.view(1, 1, mask.size(0), mask.size(1))
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    return mask.to(torch.bool)


# 测试上三角矩阵
def test_upper_triangular_matrix():
    matrix = [
        [1, 1, 1, 1, 1],
        [2, 2, 2, 2, 2],
        [3, 3, 3, 3, 3],
        [4, 4, 4, 4, 4],
        [5, 5, 5, 5, 5]
    ]
    print("原始矩阵：")
    print(np.array(matrix))
    print("\nnp.triu(matrix, k=0) 主对角线及上方")
    print(np.triu(matrix, k=0))
    print("\nnp.triu(matrix, k=1) 主对角线上方，不含对角线")
    print(np.triu(matrix, k=1))
    print("\nnp.triu(matrix, k=-1) 主对角线往下偏移一行也保留")
    print(np.triu(matrix, k=-1))


# 测试下三角矩阵
def test_lower_triangular_matrix(matrix_size):
    # shape [1, matrix_size, matrix_size]  batch维度
    matrix = np.ones((1, matrix_size, matrix_size))
    print("\n===== tril 下三角 =====")
    print("k=0：主对角线及下方")
    print(np.tril(matrix, k=0).astype('uint8')[0])
    print("\nk=1：主对角线往上偏移一行也保留")
    print(np.tril(matrix, k=1).astype('uint8')[0])
    print("\nk=-1：不含主对角线，只保留对角线下方")
    print(np.tril(matrix, k=-1).astype('uint8')[0])


# 掩码张量可视化，支持 [B, H, W] 三维掩码
def plot_mask(mask, title="mask"):
    plt.figure(figsize=(6, 6))
    # 如果是三维或四维，取第 0 个 batch
    visible_mask = mask
    while visible_mask.dim() > 2:
        visible_mask = visible_mask[0]
    plt.imshow(visible_mask.cpu().numpy(), cmap="gray")
    plt.title(title)
    plt.show()


# 计算注意力
def compute_attention(query, key, value, mask=None, dropout_layer=None):
    """
    函数功能: 自定义代码, 模拟: 注意力计算.
    :param query: 查询张量, 形状通常是: [batch_size, num_heads, seq_len, head_dim]
    :param key: 键张量, 形状通常是: [batch_size, num_heads, seq_len, head_dim]
    :param value: 值张量, 形状通常是: [batch_size, num_heads, seq_len, head_dim]
    :param mask: 可见性掩码(1=可见, 0=遮挡), 形状一般和 attention_scores 匹配.
    :param dropout_layer: 随机失活层, 防止过拟合.
    :return: (attention_output, attention_weights)
    """

    # 定义查询张量Q的特征维度.
    # 例如: query的形状是[2, 8, 4, 64] 每批2句话, 每句话有4个单词, 每个单词的维度是64.  head_dim = 64
    head_dim = query.size(-1)

    # 计算注意力分数 公式: query * key^T / sqrt(head_dim)
    attention_scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(head_dim)

    # 应用掩码, 如果 mask 不是 None, 则将 attention_scores 中对应位置的值设为 MASK_FILL_VALUE
    if mask is not None:
        keep_mask = normalize_mask(mask)
        attention_scores = attention_scores.masked_fill(~keep_mask, MASK_FILL_VALUE)

    # 应用 softmax 函数, 得到注意力分布
    # dim=-1, 在最后1个维度上进行归一化, 让每个query位置的权重总和为 1
    attention_weights = F.softmax(attention_scores, dim=-1)

    # 应用 dropout, 如果 dropout_layer 不是 None, 则进行随机失活
    if dropout_layer is not None:
        attention_weights = dropout_layer(attention_weights)

    # 返回加权和, 即注意力结果, 以及注意力分布
    # 返回两个结果: 注意力输出(融合信息) 和 注意力权重(用于可视化,调试)
    attention_output = torch.matmul(attention_weights, value)
    return attention_output, attention_weights


# 测试注意力计算
def test_compute_attention():

    # 测试位置编码 词嵌入与位置编码
    input_tensor = test_PositionalEncoding()

    # 2. 因为是自注意力机制, Q,K,V都用同一个张量.
    query = key = value = input_tensor

    # 3. 没有掩码, 调用 compute_attention()
    attention_output, attention_weights = compute_attention(query, key, value)
    print(f'attention_output shape: {attention_output.shape}')      # [2, 4, 512]
    print(f'attention_weights shape: {attention_weights.shape}')    # [2, 4, 4]
    print(' -.- ' * 10 )

    return attention_output, attention_weights


# 定义1个克隆函数 -> 实现克隆指定的模块N次, 返回N个相同模块的 列表.
def clones(module, num_copies):
    """
    函数功能: 创建 num_copies 个相同的模块, 返回一个列表. 深拷贝, 每个模块拥有独立的参数.
    :param module: 要被克隆的模块.
    :param num_copies: 克隆的次数.
    :return: 具有 num_copies 个相同模块的列表
    """
    # return nn.ModuleList([具体的深拷贝动作 for _ in range(num_copies)])
    return nn.ModuleList([copy.deepcopy(module) for _ in range(num_copies)])


# 多头注意力
class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    :param d_model: 模型维度(词向量维度).
    :param num_heads: 头数.
    :param dropout_p: 随机失活率, 默认0.1.
    """

    def __init__(self, d_model, num_heads, dropout_p=0.1):
        super().__init__()

        # assert 声明条件, 如果条件为真, 则继续执行; 如果条件为假, 则抛出 AssertionError 异常.
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"   # d_model必须能被num_heads整除

        self.d_model = d_model

        # 计算每个头的词嵌入维度
        self.head_dim = d_model // num_heads   # 512/8 = 64

        # 头数
        self.num_heads = num_heads   # 8

        # 定义4个线性层，前3个负责: Q,K,V的投影(映射), 最后1个负责: 用于输出(多头注意力机制)的结果.
        self.linear_layers = clones(nn.Linear(d_model, d_model), 4)

        # 随机失活层
        self.dropout_layer = nn.Dropout(p=dropout_p)

        # 保存注意力权重, 用于可视化 或者 分析.
        self.attention_weights = None

    def forward(self, query, key, value, mask=None):

        if mask is not None:
            # 同一个 batch 中, 不同的句子长度可能不同, 因此使用 mask 来表示填充位置, 进行掩码处理.
            mask = normalize_mask(mask)

        # 获取batch_size(局部变量, 不再往 self 上赋值)
        batch_size = query.size(0)
        print(f'batch_size: {batch_size}')

        # 线性变换: Q, K, V -> 多头注意力计算.
        # linear(x):          通过线性层 将输入映射到 d_model的维度, 即: 512
        # view(...):          把输入张量转成 [batch_size, seq_len, num_heads, head_dim] -> [2, 4, 8, 64]
        #                     ==> [batch_size, num_heads, seq_len, head_dim] -> [2, 8, 4, 64]
        # transpose(1, 2):   把 [batch_size, seq_len, num_heads, head_dim] -> [batch_size, num_heads, seq_len, head_dim]
        query, key, value = [linear_layer(input_tensor).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2) for linear_layer, input_tensor in zip(self.linear_layers, (query, key, value))]

        # 多头注意力计算
        # attention_output(注意力输出):    [batch_size, num_heads, seq_len, head_dim] -> [2, 8, 4, 64]
        # attention_weights(注意力权重):    [batch_size, num_heads, seq_len, seq_len] -> [2, 8, 4, 4]
        attention_output, self.attention_weights = compute_attention(query, key, value, mask=mask, dropout_layer=self.dropout_layer)
        print(f'attention_output shape: {attention_output.shape}')


        # 合并多头
        # 例如: [2, 8, 4, 64] -> [2, 4, 8, 64] -> [2, 4, 512]
        # contiguous(): 使张量在内存中连续存储, 以便后续的 view 操作.
        merged_output = attention_output.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.head_dim)  # 合并多头

        # 通过最后1个线性层处理, 返回结果.
        # -1: 自动计算该维度的大小
        return self.linear_layers[-1](merged_output)

# 测试多头注意力
def test_MultiHeadAttention():

    # 1. 创建多头注意力机制
    multi_head_attention = MultiHeadAttention(d_model=512, num_heads=8)

    # 2. 获取位置编码处理后的结果(词嵌入层结果 + 位置编码结果)
    input_tensor = test_PositionalEncoding()

    # 3. Q, K, V, 因为是自注意力机制, Q,K,V都用同一个张量.
    query = key = value = input_tensor

    # 4. 创建掩码张量(因果掩码, 即下三角), 形状是: [1, 1, seq_len, seq_len]
    #    位置 i 只能看到 <= i 的位置
    seq_len = input_tensor.size(1)
    mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool)).view(1, 1, seq_len, seq_len)

    # 获取多头注意力结果
    attention_output = multi_head_attention(query, key, value, mask)

    # 6. 打印输出形状, 要与输入的形状保持一致, 即: [2, 4, 512]
    print(f'(多头注意力层)output: {attention_output.shape}')

    # 7. 返回多头注意力结果, 后续可以直接用.
    return attention_output

#  9. 初始化前馈全连接层(它包含2个全连接层) -> 对注意力层的结果进一步加工(强化特征)
class FeedForward(nn.Module):
    # 1. 初始化函数
    # 参1: 输入数据的词向量维度(例如: 512), 参2: 前馈全连接层维度(例如: 2048), 参3: 随机失活概率(例如: 0.1)
    def __init__(self, d_model, d_ff, dropout_p=0.1):
        # 1. 初始化父类成员.
        super().__init__()
        # 2. 定义第1个全连接层, 输入维度: d_model, 输出维度: d_ff
        self.linear_layer_1 = nn.Linear(d_model, d_ff)     # 512维 -> 2048维
        # 3. 定义第2个全连接层, 输入维度: d_ff, 输出维度: d_model
        self.linear_layer_2 = nn.Linear(d_ff, d_model)     # 2048维 -> 512维
        # 4. 创建随机失活层.
        self.dropout_layer = nn.Dropout(p=dropout_p)

    # 2. 前向传播 -> 实现前馈全连接层的计算流程.
    def forward(self, hidden_states):
        # 1. 通过第1个全连接层, 映射到 d_ff的维度.
        hidden_states = self.linear_layer_1(hidden_states)
        # 2. 通过激活函数处理(Relu会把负值变为0, 保留正数, 增加了非线性功能) -> 通过随机失活处理.
        hidden_states = self.dropout_layer(F.relu(hidden_states))
        # 3. 通过第2个全连接层, 映射到 d_model的维度.
        hidden_states = self.linear_layer_2(hidden_states)
        # 4. 返回结果.
        return hidden_states

# 测试前馈全连接层
def test_FeedForward():
    # 1. 获取多头注意力层结果.
    attention_output = test_MultiHeadAttention()        # 形状: [2, 4, 512]
    # 2. 创建前馈全连接层对象.
    feed_forward_layer = FeedForward(d_model=512, d_ff=2048)
    # 3. 将多头注意力层结果, 送给前馈全连接层处理.
    feed_forward_output = feed_forward_layer(attention_output)
    # 4. 输出结果.
    print(f'(前馈全连接层)output: {feed_forward_output.shape}')        # torch.Size([2, 4, 512])
    # 5. 返回结果.
    return feed_forward_output

# 规划化层
class LayerNorm(nn.Module):

    def __init__(self, d_model, eps=1e-6):
        """
        :param d_model: 需要标准化的特征维度
        :param eps: 避免除以0, 默认1e-6
        """
        super().__init__()

        self.d_model = d_model

        # 定义可学习的缩放系数scale, 初始化为1, 形状为: [d_model]
        # scale的作用: 对标准化后的数据进行缩放.
        self.scale = nn.Parameter(torch.ones(d_model))
        # 定义可学习的偏置系数bias(平移系数), 初始化为0, 形状为: [d_model]
        # bias的作用: 对标准化后的数据进行平移.
        self.bias = nn.Parameter(torch.zeros(d_model))
        # 定义eps: 小常数, 防止分母变为0.
        self.eps = eps

    # 2. 前向传播 -> 实现对张量的标准化处理.
    def forward(self, hidden_states):
        # hidden_states的形状: [batch_size, seq_len, d_model] -> [2, 4, 512]
        # 1. 计算最后1维(词向量维度)的均值.
        # 参1: -1表示最后1维,   keepdim=True 表示保持维度.
        feature_mean = hidden_states.mean(-1, keepdim=True)  # 形状: [2, 4, 512] -> [2, 4, 1]

        # 2. 计算最后1维的标准差(unbiased=False 使用总体标准差, 与 LayerNorm 定义一致)
        feature_std = hidden_states.std(-1, keepdim=True, unbiased=False)  # 形状: [2, 4, 512] -> [2, 4, 1]

        # 3. 标准化处理 -> 回顾线性公式: y = kx + b -> scale * x + bias
        return self.scale * (hidden_states - feature_mean) / (feature_std + self.eps) + self.bias


# 测试规范化层
def test_LayerNorm():
    # 1. 获取前馈全连接层结果.作为输入（其实本来就是）
    feed_forward_output = test_FeedForward()        # 形状: [2, 4, 512]

    layer_norm = LayerNorm(d_model=512)

    norm_output = layer_norm(feed_forward_output)

    print(f'(规范化层)output: {norm_output.shape}')

    return norm_output


# 测试代码
if __name__ == '__main__':
    # 1. 测试 上三角矩阵.
    test_upper_triangular_matrix()

    # 2. 测试 下三角矩阵.
    test_lower_triangular_matrix(matrix_size=4)

    # 3. 测试: 掩码张量的可视化. (需要图形界面, 故默认不执行)
    # plot_mask(mask, title="掩码")

    # 4. 测试: 注意力机制.
    test_compute_attention()

    # 5. 测试: 多头注意力机制.
    test_MultiHeadAttention()

    # 6. 测试: 前馈全连接层.
    test_FeedForward()

    # 7. 测试: 规范化层.
    test_LayerNorm()
