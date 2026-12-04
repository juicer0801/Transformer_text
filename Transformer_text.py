from unittest import result

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import copy
import numpy as np
import matplotlib.pyplot as plt


# 自定义词嵌入类，用来模拟词嵌入
class Embedding(nn.Module):

    """
    Embedding layer
    初始化参数：词汇表大小，嵌入大小
    :param vocab_size: 词汇表大小
    :param embedding_size: 嵌入大小
    :return: 嵌入向量
    """

    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.embedding = nn.Embedding(vocab_size, embedding_size)     # 嵌入层

    # 前向传播
    def forward(self, x):
        # 嵌入向量乘以sqrt(d_model)
        # 缩放的目的: 为了平衡梯度, 避免梯度消失 或者 梯度爆炸.
        return self.embedding(x) * math.sqrt(self.embedding_size)

# 测定自定义的Embedding层
def test_Embedding():

    vocab_size = 1000
    embedding_size = 10
    my_embedding = Embedding(vocab_size, embedding_size)

    # 生成一个 tensor 作为输入 包含2个句子, 每个句子4个单词
    input = torch.tensor([
        [100, 2, 421, 300],
        [500, 888, 306, 509]
    ])

    # 前向传播
    result = my_embedding(input)

    # 输出结果
    print(f'result: {result}, result shape: {result.shape}')

# 自定义位置编码类，模拟位置编码
class PositionalEncoding(nn.Module):

    def __init__(self, positionalencoding_size, dropout=0.1, max_len=60):

        """
        Positional Encoding Layer   初始化参数：位置编码大小，dropout率，最大长度
        :param positionalencoding_size: 位置编码大小
        :param dropout: dropout率
        :param max_len: 最大长度
        """

        super().__init__()

        # 定义 dropout 层
        self.dropout = nn.Dropout(p=dropout)

        # 创建位置编码矩阵,pe就是位置编码(positional encoding)
        # pe.shape: [max_len, positionalencoding_size] 即pe[60, 512]
        pe = torch.zeros(max_len, positionalencoding_size)

        # 定义一个位置矩阵position， 形状为[max_len, 1]
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # 定义一个除数矩阵div_term
        div_term = torch.exp(torch.arange(0, positionalencoding_size, 2).float() * (-math.log(max_len) / positionalencoding_size))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return x




if __name__ == '__main__':
    test_Embedding()
