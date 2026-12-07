from encoder_sublayer import *
from encoder_element import *
from input import *


# 1. 初始化编码器层 -> 所谓的编码器层, 就是把刚才的两个子层合二为一串起来.
class EncoderLayer(nn.Module):
    # 1. 初始化函数.
    def __init__(self, d_model, self_attn, feed_forward, dropout=0.1):
        """
        函数功能: 初始化参数.
        :param d_model: 词嵌入维度, 例如: 512
        :param self_attn: 多头注意力(对象)
        :param feed_forward: 前馈全连接层(对象)
        :param dropout: 随机失活概率, 例如: 0.1
        """
        # 1. 初始化父类成员.
        super().__init__()

        # 2. 保存子层实例.
        self.d_model = d_model
        self.self_attn = self_attn
        self.feed_forward = feed_forward

        # 3. 克隆 两个自称连接结构.
        self.sublayer = clones(SublayerConnection(d_model, dropout), 2)     # [子层对象1, 子层对象2]


    # 2. 前向传播函数.
    def forward(self, input, mask):
        # 1. 第1层 子层连接: 自注意力层.
        input = self.sublayer[0](input, lambda x: self.self_attn(x, x, x, mask))

        # 2. 第2层 子层连接: 前馈全连接层.
        input = self.sublayer[1](input, lambda x: self.feed_forward(x))

        # 3. 返回结果
        return input


# 测试编码器层
def test_encoderLayer():

    # 1. 准备数据, 即位置编码后的数据
    input = test_PositionalEncoding()
    print(f'input: {input.shape}')

    # 2. 实例化子层
    # 2.1 实例化多头注意力层
    self_multi_attn = MultiHeadAttention(num_heads =8, d_model=512)

    # 2.2 实例化前馈全连接层
    feed_forward = FeedForward(d_model=512, d_ff=2048)

    # 3. 实例化编码器层
    encoder_layer = EncoderLayer(d_model=512, self_attn=self_multi_attn, feed_forward=feed_forward, dropout=0.1)
    print(f'encoder_layer: {encoder_layer}')

    # 4. 构建掩码张量, 形状: [batch_size, seq_len, seq_len] -> [2, 4, 4]
    mask = torch.zeros(2, 4, 4)

    # 5. 前向传播
    encoder_output = encoder_layer(input, None)

    # 5. 打印结果
    print(f'编码器层输出形状: {encoder_output.shape}')      # [batch_size, seq_len, d_model] ->  [2, 4, 512]
    print(f'编码器层的输出内容: {encoder_output}')
    print(f'编码器层的输出内容: {encoder_output[:1, :2, :5]}')       # 第1个句子, 前2个单词, 每个单词的前5个特征
    print(' -.- ' * 10)

    print(f'编码器层对象: \n{encoder_layer}')


# 测试
if __name__ == '__main__':
    test_encoderLayer()
