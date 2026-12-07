"""
子层连接(残差连接 + 规范化).

修正说明见 README.md:
    1. from encoder import * / from Transformer_text import * 改为显式 import(依赖关系不变)
    2. 统一参数名: embedding_size -> d_model, dropout -> dropout_p
    3. 修正调用处的参数名不匹配问题(原代码会直接抛 TypeError)
    4. 统一变量名: input -> hidden_states, my_result -> output
    5. 清理大段注释掉的死代码
"""

import torch
import torch.nn as nn

from encoder_element import LayerNorm, MultiHeadAttention, FeedForward
from input import test_PositionalEncoding


#  1. 初始化子层连接结构, 核心是: 残差连接 + 规范化层, 让模型训练更稳定, 避免梯度消失或者梯度爆炸.
class SublayerConnection(nn.Module):
    # 1. 初始化函数.
    def __init__(self, d_model, dropout_p=0.1):
        """
        函数功能: 初始化子层连接结构(参数的)
        :param d_model: 输入的维度, 即: 词向量维度.
        :param dropout_p: 随机失活的概率
        """

        super().__init__()

        # 定义层规范化结构.
        self.layer_norm = LayerNorm(d_model)

        # 定义随机失活结构.
        self.dropout_layer = nn.Dropout(p=dropout_p)

    # 2. 前向传播函数.
    def forward(self, hidden_states, sublayer):
        """
        函数功能: 前向传播(输入 hidden_states 和子层结构, 输出子层连接结果)
        :param hidden_states: 输入张量, 形状 [batch_size, seq_len, d_model]
        :param sublayer: 子层结构
        :return: 子层连接结果, 形状与 hidden_states 一致
        """

        # 子层的核心逻辑: 有两种常见的实现方式.
        # 方式1(大多数场景都用这个): 先子层处理, 再残差连接, 层规范化
        #             随机失活     层规范化    子层处理       残差连接
        # 方式2: 先规范化层, 再子层处理, 残差连接(本实现采用)
        # 感兴趣, 代码自己写, 代码一样, 就是顺序不同.

        # 返回结果.
        return hidden_states + self.dropout_layer(sublayer(self.layer_norm(hidden_states)))


#  2. 测试子层连接结构.
def test_sublayer_connection():
    """
    测试子层连接结构的完整流程
        1. 准备输入数据(词嵌入 + 位置编码)
        2. 实例化子层连接结构.
        3. 定义子层函数 (这里用 多头注意力 / 前馈全连接 作为示例)
        4. 通过子层连接处理输入, 验证残差连接和规范化的效果
    :return: 子层连接结果
    """

    # 1. 准备输入数据(词嵌入 + 位置编码),本来子层的原始输入也是位置编码之后
    hidden_states = test_PositionalEncoding()

    # 2. 实例化子层连接结构.
    sublayer_connection = SublayerConnection(d_model=512, dropout_p=0.1)

    # 3. 定义子层对象 -> 充当子层处理, 可以是: 多头注意力层对象(Multi-Head Attention),
    #    前馈全连接层对象(Feed Forward)

    # 思路1: 采用函数嵌套(闭包写法)实现, 定义子层函数 -> 一个可调用的对象, 接受x, 返回处理结果.
    # def sublayer(x):
    #     # 3.1 创建 多头注意力层对象(Multi-Head Attention)
    #     multi_head_attention = MultiHeadAttention(d_model=512, num_heads=8)
    #     # 3.2 计算 注意力, 并返回, 因为是自注意力, 所以: Q=K=V=x
    #     return multi_head_attention(x, x, x)

    # 思路2: 采用匿名函数(Lambda表达式实现)

    # 4. 通过子层连接处理输入, 验证残差连接和规范化的效果
    #    多头注意力子层
    multi_head_attention = MultiHeadAttention(d_model=512, num_heads=8)
    attention_output = sublayer_connection(hidden_states, lambda x: multi_head_attention(x, x, x))

    print(f'attention_output.shape: {attention_output.shape}') # 子层处理结果: torch.Size([2, 4, 512])

    #    前馈全连接子层
    feed_forward_layer = FeedForward(d_model=512, d_ff=2048)
    feed_forward_output = sublayer_connection(attention_output, lambda x: feed_forward_layer(x))

    print(f'feed_forward_output.shape: {feed_forward_output.shape}') # torch.Size([2, 4, 512])

    return feed_forward_output


if __name__ == '__main__':
    test_sublayer_connection()
