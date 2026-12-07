"""
案例:
    演示下 masked_fill()函数的用法 -> 掩码操作.
"""

# 导包
import torch

# 掩码填充值: 被遮挡位置填入的极小数, 常用于注意力机制的遮挡
MASK_FILL_VALUE = -1e9


def main():
    # 1. 生成1个随机整数张量, 取值范围: [1, 10), shape: [3, 5]
    input_tensor = torch.randint(1, 10, (3, 5))
    print(f'input_tensor: \n{input_tensor}, shape: {input_tensor.shape}')

    # 2. 定义掩码张量mask
    mask = torch.tensor([
        [1, 2, 3, 0, 0],
        [2, 3, 4, 0, 0],
        [2, 3, 4, 1, 0]
    ])

    # 3. 处理mask, 把非0的值都改成1
    mask[mask != 0] = 1
    print(f'mask: \n{mask}, shape: {mask.shape}')

    # 4. 用 masked_fill()函数处理 input_tensor, 进行掩码操作.
    # 参1: 要被处理的张量
    # 参2: mask == 0: 布尔条件, 找到mask中值为0的位置.
    # 参3: 把input_tensor中对应mask为0位置的元素, 替换成 MASK_FILL_VALUE
    #      (一个非常小的数, 常用于注意力机制的遮挡)
    output_tensor = torch.masked_fill(input_tensor, mask == 0, MASK_FILL_VALUE)

    # 5. 打印结果.
    print(f'output_tensor: \n{output_tensor}, shape: {output_tensor.shape}')


if __name__ == '__main__':
    main()
