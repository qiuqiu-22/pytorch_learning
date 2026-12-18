import torch
import torch.nn as nn

# 池化层 Pooling Layer
# 池化层将图片缩小，保留最重要的信息，减少计算量。

# 降维 减少特征图的尺寸
# 增加感受野 让后面的卷积核看到更大区域
# 防止过拟合 减少参数数量
# 平移不变性 微小的移动不影响检测结果

# Ⅰ. 最大池化（MaxPooling）
# 在 2x2 窗口内取最大值
x = torch.tensor([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16]
], dtype=torch.float32).reshape(1, 1, 4, 4)

print("原始输入:")
print(x[0, 0])

max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
max_out = max_pool(x)

print("\n最大池化后 (2x2窗口, stride=2):")
print(max_out[0, 0])

# Ⅱ. 平均池化（AvgPooling）
# 在 2x2 窗口内取平均值

avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)
avg_out = avg_pool(x)

print("平均池化后:")
print(avg_out[0, 0])