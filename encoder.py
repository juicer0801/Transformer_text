"""
案例:
    代码演示 编码器的代码实现.

总结:
    1. 编码器 默认有6个 编码器层.
    2. 每个 编码器层 默认有2个子层.
        多头注意力子层
        前向传播子层
    3. 还有 残差连接 + 规范化层
"""

import torch
from encoder_layer import *

# 定义编码器类
class Encoder(nn.Module):

    def __init__(self, encoder_layer, num_layers):
        """
        函数功能: 初始化编码器
        :param encoder_layer: 单个编码器层
        :param num_layers: 编码器层数量
        """

        super().__init__()

        # 保存编码器层
        # clone 多个编码器层，encoder_layers 是一个列表，包含多个编码器层
        self.layers = clones(encoder_layer, num_layers)

        # 保存规范化层
        # encoder_layer.d_model: 模型的维度,是从编码器层实例化时传入的参数中获取的
        self.norm = LayerNorm(encoder_layer.d_model)

    def forward(self, input, mask):
        """
        函数功能: 编码器前向传播
        :param input: 输入 维度: [batch_size, seq_len, d_model] -> [2, 4, 512]
        :param mask: 掩码 维度: [batch_size, seq_len, seq_len] -> [8, 4, 4]
        :return: 输出 维度: [batch_size, seq_len, d_model] -> [2, 4, 512]
        """
        # 遍历每个编码器层，并进行前向传播
        # 具体逻辑：输入和掩码传入每个编码器层，并更新输入
        for layer in self.layers:
            input = layer(input, mask)

        # 最后进行规范化处理
        return self.norm(input)

# 测试编码器
def test_Encoder():

    # 直接获取位置编码后的数据
    input = test_PositionalEncoding()

    # 2. 构建单个编码器层(作为基础单元)
    # 2.1 创建多头注意力层的对象.
    multi_head_attention_layer = MultiHeadAttention(d_model=512, num_heads=8)
    # 2.2 创建前馈全连接层对象.
    feed_forward_layer = FeedForward(d_model=512, d_ff=2048)
    # 2.3 创建编码器层对象.
    # 创建前面两个就是为了给编码器层传入参数
    encoder_layer = EncoderLayer(512, multi_head_attention_layer, feed_forward_layer)
    print(f'编码器层的参数: {encoder_layer}')
    print('-.-' * 10)

    # 3. 构建编码器
    encoder = Encoder(encoder_layer, num_layers=6)
    print(f'编码器的参数: {encoder}')
    print('-.-' * 10)

    # 4. 构建掩码张量, 形状: [batch_size, seq_len, seq_len] -> [2, 4, 4]
    mask = torch.zeros(2, 4, 4)
    print(f'掩码张量的形状: {mask.shape}')
    print(f'掩码张量的内容: {mask}')
    print('-.-' * 10)

    # 5. 前向传播
    output = encoder(input, mask)
    print(f'编码器输出形状: {output.shape}')
    print(f'编码器的输出内容: {output[:1, :2, :5]}')
    print('-.-' * 10)

    # 6. 打印结果
    print(f'编码器的输出形状: {output.shape}')
    print(f'编码器的参数: {encoder}')
    print('-.-' * 10)

    # 7. 观察原始数据和编码器输出数据·
    print(f'原始数据形状: {input.shape}')
    print(f'原始数据内容: {input[:1, :2, :5]}')
    print('-.-' * 10)
    print(f'编码器输出数据形状: {output.shape}')
    print(f'编码器输出数据内容: {output[:1, :2, :5]}')
    print('-.-' * 10)

if __name__ == '__main__':
    test_Encoder()

