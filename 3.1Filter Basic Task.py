import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# Ⅰ. 卷积核（Filter/Kernel）

# 定义一个卷积层
# 输入通道 in_channels = 1（灰度图）
# 输出通道 out_channels = 8（8个不同的特征提取器）
# 卷积核大小 kernel_size = 3 × 3
# 滑动步长 stride = 1
conv = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, stride=1, padding=0)

print(f"卷积核形状: {conv.weight.shape}")

# Ⅱ. 步长（Stride）和填充（Padding）

# 步长：卷积核每次移动的像素数
# 输入 5x5
input_img = torch.tensor([
    [1, 1, 1, 0, 0],
    [0, 1, 1, 1, 0],
    [0, 0, 1, 1, 1],
    [0, 0, 1, 1, 0],
    [0, 1, 1, 0, 0]
], dtype=torch.float32).reshape(1, 1, 5, 5)

# 卷积核 3x3
kernel = torch.tensor([
    [1, 0, 1],
    [0, 1, 0],
    [1, 0, 1]
], dtype=torch.float32).reshape(1, 1, 3, 3)

# stride = 1
out1 = F.conv2d(input_img, kernel, stride=1)
print(f"stride=1 输出尺寸: {out1.shape}")
print(f"out1: {out1}")
# stride = 2
out2 = F.conv2d(input_img, kernel, stride=2)
print(f"stride=2 输出尺寸: {out2.shape}")
print(f"out2: {out2}")

# 填充：在边缘补零，控制输出尺寸
# 无填充
out_no_pad = F.conv2d(input_img, kernel, padding=0)
print(f"无填充: {out_no_pad.shape}")
print(f"out_no_pad: {out_no_pad}")
# padding = 1
out_pad = F.conv2d(input_img, kernel, padding=1)
print(f"padding = 1: {out_pad.shape}")
print(f"out_pad: {out_pad}")

# Ⅲ. 输出尺寸计算

# 输出尺寸 = (输入尺寸 - 卷积核尺寸 + 2 * 填充) / 步长 + 1
def calc_output_size(input_size, kernel_size, padding, stride):
    return (input_size - kernel_size + 2 * padding) // stride + 1

print(calc_output_size(32, 3, 1, 1))
print(calc_output_size(32, 5, 0, 1))

# 多通道卷积

# 输入层：3 通道（RGB 图片），尺寸 32×32
x = torch.randn(1, 3, 32, 32)  # (batch, channels, height, width)

# 卷积层：3 通道 → 16 通道，3×3 卷积
multi_channel_conv = nn.Conv2d(3, 16, kernel_size=3, padding=1)
multi_channel_out = multi_channel_conv(x)

print(f"输入形状: {x.shape}")
print(f"输出形状: {multi_channel_out.shape}")
print(f"卷积核形状: {multi_channel_conv.weight.shape}")

# Ⅳ. 可视化卷积效果 -> 边缘检测

# 一张模拟图片
img = torch.zeros(1, 1, 28, 28)
img[0, 0, 10:18, 10:18] = 1

# 创建画布
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.imshow(img[0, 0], cmap='gray')
ax1.set_title('原始图片')
ax1.axis('off')

im = ax2.imshow(torch.zeros(28, 28), cmap='gray', vmin=-10, vmax=10)
ax2.set_title('边缘检测结果')
ax2.axis('off')

title = ax2.text(0.5, -0.1, '', transform=ax2.transAxes, ha='center')

def update(center):
    kernel = torch.tensor([[
        [-1, -1, -1],
        [-1, center, -1],
        [-1, -1, -1]
    ]], dtype=torch.float32).reshape(1, 1, 3, 3)
    
    out = F.conv2d(img, kernel, padding=1)
    im.set_data(out[0, 0])
    title.set_text(f'卷积核中心值 = {center:.1f}')
    return [im, title]

ani = FuncAnimation(fig, update, frames=[i/2 for i in range(0, 21)], interval=500, repeat=True)
plt.show()