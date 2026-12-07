"""
词嵌入层(Embedding) + 位置编码层(PositionalEncoding).

修正说明见 README.md:
    1. 删除无意义 import: from unittest import result / copy / numpy / matplotlib
    2. 统一参数名: embedding_size / positionalencoding_size -> d_model, dropout -> dropout_p
    3. 统一变量名: input -> input_ids, result -> embedding_output / positional_output
    4. 修正 PositionalEncoding 的参数名不匹配 与 位置编码形状广播 Bug
"""

import math

import torch
import torch.nn as nn


# 自定义词嵌入类，用来模拟词嵌入
class Embedding(nn.Module):

    """
    Embedding layer
    初始化参数：词汇表大小，词向量维度
    :param vocab_size: 词汇表大小
    :param d_model: 词向量维度(统一用 d_model 表示嵌入维度)
    :return: 嵌入向量
    """

    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embedding_layer = nn.Embedding(vocab_size, d_model)     # 嵌入层

    # 前向传播
    def forward(self, input_ids):
        # 嵌入向量乘以sqrt(d_model)
        # 缩放的目的: 为了平衡梯度, 避免梯度消失 或者 梯度爆炸.
        return self.embedding_layer(input_ids) * math.sqrt(self.d_model)


# 测定自定义的Embedding层
def test_Embedding():

    vocab_size = 1000
    d_model = 10
    embedding_layer = Embedding(vocab_size, d_model)

    # 生成一个 tensor 作为输入 包含2个句子, 每个句子4个单词
    input_ids = torch.tensor([
        [100, 2, 421, 300],
        [500, 888, 306, 509]
    ])

    # 前向传播
    embedding_output = embedding_layer(input_ids)

    # 输出结果
    print(f'embedding_output: {embedding_output}, result shape: {embedding_output.shape}')

    return embedding_output


# 自定义位置编码类，模拟位置编码
class PositionalEncoding(nn.Module):

    def __init__(self, d_model, dropout_p=0.1, max_len=60):

        """
        本质就是位置编码的计算公式
        Positional Encoding Layer   初始化参数：词向量维度，dropout率，最大长度
        :param d_model: 词向量维度
        :param dropout_p: dropout率
        :param max_len: 最大长度
        """

        super().__init__()

        self.d_model = d_model
        self.max_len = max_len

        # 定义 dropout 层
        self.dropout_layer = nn.Dropout(p=dropout_p)

        # 创建位置编码矩阵, positional_encoding 就是位置编码(positional encoding)
        # 形状: [max_len, d_model] 即 [60, 512]
        positional_encoding = torch.zeros(max_len, d_model)

        # 定义1个位置列向量, 范围: 0 ~ max_len - 1, 形状 [max_len, 1]
        position_index = torch.arange(0, max_len).unsqueeze(1)

        # 缩放因子, 形状 [ceil(d_model/2)]
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        # 奇偶位置的计算公式不同, 顺便把 position_index 乘回去
        positional_encoding[:, 0::2] = torch.sin(position_index * div_term)
        # d_model 为奇数时, cos 分支需要截断, 否则列数对不上
        odd_column_count = positional_encoding[:, 1::2].size(1)
        positional_encoding[:, 1::2] = torch.cos(
            position_index * div_term[:odd_column_count]
        )

        # 将位置编码矩阵的形状调整为 [1, max_len, d_model]
        # 注意: 这里只做 unsqueeze, 不能再做 transpose(0, 1)
        #       否则形状变成 [max_len, 1, d_model], 与词向量相加时会广播失败
        positional_encoding = positional_encoding.unsqueeze(0)

        # 注册位置编码矩阵为缓冲区，使其不参与梯度计算
        self.register_buffer('positional_encoding', positional_encoding)

    def forward(self, word_embeddings):

        # 这个代码的核心是: 把 '词向量' 和 '位置编码' 进行相加(融合)
        seq_len = word_embeddings.size(1)
        if seq_len > self.max_len:
            raise ValueError(f'序列长度 {seq_len} 超过 max_len={self.max_len}')

        word_embeddings = word_embeddings + self.positional_encoding[:, :seq_len]

        return self.dropout_layer(word_embeddings)


# 测试位置编码类
def test_PositionalEncoding():

    vocab_size = 1000
    d_model = 512

    # 创建词嵌入层
    embedding_layer = Embedding(vocab_size, d_model)

    # 生成一个 tensor 作为输入 包含2个句子, 每个句子4个单词
    input_ids = torch.tensor([
        [100, 2, 421, 300],
        [500, 888, 306, 509]
    ])

    # 计算词嵌入结果
    embedding_output = embedding_layer(input_ids)

    # 创建位置编码层
    positional_encoding_layer = PositionalEncoding(d_model=d_model, dropout_p=0.1)

    # 前向传播
    positional_output = positional_encoding_layer(embedding_output)

    # 输出结果
    print(f'positional_output: {positional_output}, result shape: {positional_output.shape}')

    return positional_output


if __name__ == '__main__':
    test_Embedding()
    test_PositionalEncoding()
