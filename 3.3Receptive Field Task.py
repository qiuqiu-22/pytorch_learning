import torch
import torch.nn as nn

# 感受野（Receptive Field）
# 感受野是输出像素在输入图片上看到的区域大小

def calculate_receptive_field(layers):
    """
    计算经过多层卷积/池化后的感受野
    layers: [(kernel_size, stride), ...]
    """
    rf = 1  # 初始感受野
    for k, s in layers:
        rf = rf + (k - 1) * s
    return rf

# 例子：两层 3x3 卷积，stride=1
layers = [(3, 1), (3, 1)]
print(f"两层 3x3 卷积的感受野: {calculate_receptive_field(layers)}")

# 例子：一层 3x3 卷积 + 一层 2x2 池化
layers2 = [(3, 1), (2, 2)]
print(f"3x3卷积 + 2x2池化的感受野: {calculate_receptive_field(layers2)}")