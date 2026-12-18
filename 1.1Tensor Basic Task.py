import torch

# 初始Tensor - Tensor是PyTorch中的基本数据结构，可以理解为“可以跑在GPU上的多维数组”

# Ⅰ. CPU 上 Tensor 的基本操作
print("\n--- CPU 上 Tensor 的基本操作 ---")
# 一维 Tensor
a = torch.tensor([1, 2, 3])
print("a:\n", a)

# 2行3列全零矩阵
b = torch.zeros(2, 3)
print("b:\n", b)

# 2行2列全1矩阵
c = torch.ones(2, 2)
print("c:\n", c)

# 随机矩阵 - 均匀分布0-1
d = torch.rand(3, 3)
print("d:\n", d)

# 随机矩阵 - 标准正态分布
e = torch.randn(2, 4)
print("e:\n", e)

# 等差序列
f = torch.arange(0, 10, 2)  # start, end, step
print("f:\n", f)

# 全为某个值
g = torch.full((2, 3), 7)  # 2行3列，全部填7
print("g:\n", g)

# Ⅱ. 查看 CPU 上 Tensor 的基础属性
# 创建 Tensor
x_cpu = torch.rand(3, 4)
print("\n--- 属性查看 ---")
# 查看属性
print("x 的形状:", x_cpu.shape)
print("x 的数据类型:", x_cpu.dtype)
print("x 所在的设备:", x_cpu.device)
print("x 的维度数:", x_cpu.ndim)
print("x 的元素总数:", x_cpu.numel())

# Ⅲ. 在 GPU 上创建 Tensor
# 检查 GPU 是否可用
if torch.cuda.is_available():
    device = torch.device("cuda")
    print("\n--- 使用 GPU 创建 Tensor ---")
    
    # 1. 直接在 GPU 上创建
    x_gpu1 = torch.rand(3, 3, device=device)
    print("x_gpu1 设备:", x_gpu1.device)
    
    # 2. 将 CPU 上的 Tensor 转移到 GPU 上
    x_gpu2 = x_cpu.to(device)
    print("x_gpu2 设备:", x_gpu2.device)
    
    # 3. 再移回 CPU
    x_back = x_gpu2.cpu()
    print("x_back 设备:", x_back.device)
else:
    pass

# Ⅳ. 切片和索引（ [行, 列] ）
print("\n--- 索引和切片 ---")
# 创建一个 4x4 的矩阵
matrix = torch.arange(16).reshape(4, 4)
print("原始矩阵:\n", matrix)

# 单个元素
print("第0行第1列:", matrix[0, 1])

# 切片：取前两行
print("前两行:\n", matrix[:2])

# 切片：取后两列
print("后两列:\n", matrix[:, 2:])

# 切片：取第1行、第2行，第1列、第2列
print("中间子矩阵:\n", matrix[1:3, 1:3])

# 步长：隔一行取一行
print("隔行取:\n", matrix[::2])

# 布尔索引：取出所有大于5的元素 结果为一维的行向量
mask = matrix > 5
print("大于5的元素:", matrix[mask])

# Ⅴ. 变形（RESHAPE）
print("\n--- 变形操作 ---")
# 创建一个 1x12 的行向量
vec = torch.arange(12)
print("原始向量:", vec)

# 变成 3x4 的矩阵
tensor_2d = vec.reshape(3, 4)
print("reshape(3,4):\n", tensor_2d)

# 变成 2x2x3 的三维张量
# 三维张量：(batch_size, height, width)
tensor_3d = vec.reshape(2, 2, 3)  # 两个2行3列的三维张量
print("reshape(2,2,3):\n", tensor_3d)

# 使用 -1 自动推断维度
# 不被整除会报错 RuntimeError，不可以有多个 -1
auto = vec.reshape(2, -1)
print("reshape(2, -1):\n", auto)

# 展平（flatten）：把任意维度的张量变成一维
flat = tensor_2d.flatten()
print("tensor_2d展平后:", flat)

# 转置（只对2D矩阵有效）
transposed = tensor_2d.T
print("tensor_2d转置:\n", transposed)

# Ⅵ. 小练习
# 1. 在 GPU 上创建一个 5x5 的随机矩阵（标准正态分布）
# 2. 提取它的第 2 行和第 4 行（索引从0开始）
# 3. 提取它的第 1~3 列（不包含第4列）
# 4. 把提取出来的子矩阵变形为 1x10 的行向量
# 5. 打印这个行向量的形状和设备
print("\n--- 小练习 ---")
if torch.cuda.is_available():
    device = torch.device("cuda")
    # 1. 创建 5x5 随机矩阵
    mat = torch.randn(5, 5, device=device)
    print("原始矩阵形状:", mat.shape)
    
    # 2. 提取第2行和第4行
    rows = mat[[1, 3], :]
    print("提取的行形状:", rows.shape)
    
    # 3. 提取第1~3列
    cols = mat[:, 1:4]
    print("提取的列形状:", cols.shape)
    
    # 4. 变形为 1x10 行向量
    vector = cols.reshape(1, -1)

    # 5. 打印这个行向量的形状和设备
    print("变形后形状:", vector.shape)
    print("元素总数:", vector.numel())
    print("设备:", vector.device)