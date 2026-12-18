import torch

# 学习 PyTorch 的数学运算

# Ⅰ. 学习逐元素运算操作
print("\n--- 逐元素运算 ---")

# 创建两个 Tensor
a = torch.tensor([1.0, 2.0, 3.0, 4.0])
b = torch.tensor([5.0, 6.0, 7.0, 8.0])

print("a:", a)
print("b:", b)

# 加减乘除
print("a + b:", a + b)
print("a - b:", a - b)
print("a * b:", a * b)
print("a / b:", a / b)

# 幂运算
print("a ** 2:", a ** 2)
print("torch.sqrt(a):", torch.sqrt(a))

# 常用数学函数
print("torch.exp(a):", torch.exp(a))
print("torch.log(a):", torch.log(a))
print("torch.sin(a):", torch.sin(a))

# Ⅱ. 矩阵乘法
print("\n--- 矩阵乘法 ---")

# 2D 矩阵乘法：torch.mm() 或 @ 运算符
# 规则： (m, n) @ (n, p) = (m, p)
A = torch.randn(3, 4)
B = torch.randn(4, 5)
C = torch.mm(A, B)
print("A 形状:", A.shape)
print("B 形状:", B.shape)
print("C = A @ B 形状:", C.shape)
print("\nA:", A)
print("B:", B)
print("C:", C)

# 矩阵乘向量的特殊情况
vec = torch.randn(4)
result = A @ vec
print("\n矩阵乘向量结果形状:", result.shape)
print("result:", result)

# 批量矩阵乘法：torch.bmm()
# 场景：同时计算多组矩阵乘法
batch_A = torch.randn(2, 3, 4)
batch_B = torch.randn(2, 4, 5)
batch_C = torch.bmm(batch_A, batch_B)
print("\n批量矩阵乘法:")
print("batch_A 形状:", batch_A.shape)
print("batch_B 形状:", batch_B.shape)
print("batch_C 形状:", batch_C.shape)
print("\nbatch_A:", batch_A)
print("batch_B:", batch_B)
print("batch_C:", batch_C)

# Ⅲ. 广播机制
print("\n--- 广播机制 ---")

# 例1：矩阵 + 标量
mat = torch.ones(3, 3)
print("3x3 全1矩阵:", mat)
print("mat + 5:", mat + 5)  # 5 被广播到所有位置

# 例2：矩阵 + 行向量
row = torch.tensor([1, 2, 3])
print("\n行向量:", row)
print("矩阵 + 行向量:", mat + row)  
# 行向量被"复制"成3行，然后逐元素相加

# 例3：矩阵 + 列向量
col = torch.tensor([[1], [2], [3]])
print("\n列向量:\n", col)
print("矩阵 + 列向量:\n", mat + col)
# 列向量被"复制"成3列，然后逐元素相加

# 例4：更复杂的广播
broad_a = torch.randn(2, 1, 3)
broad_b = torch.randn(1, 4, 1)
broad_c = broad_a + broad_b
print("\n复杂广播示例:")
print(f"a.shape: {broad_a.shape}")
print(f"b.shape: {broad_b.shape}")
print(f"c.shape: {broad_c.shape}")
# 广播规则（从后往前比较）：
# 1. 如果两个维度相等，正常运算
# 2. 如果一个是1，另一个大于1，广播为大的那个
# 3. 如果两个都不相等且都不是1，报错

# Ⅳ. in-place操作和数据类型
print("\n--- in-place 操作 ---")

x = torch.tensor([1.0, 2.0, 3.0])
print("原始 x:", x)

# 普通操作：创建新 Tensor
y = x.add(10)
print("x.add(10) 后 x 不变:", x)
print("返回的新 y:", y)

# in-place 操作：修改原 Tensor
x.add_(10)
print("x.add_(10) 后 x 被修改:", x)

# 其他 in-place 操作
x.mul_(2)
print("x.mul_(2):", x)

# 默认类型是 int64
dtype_a = torch.tensor([1, 2, 3])
print("整数默认类型:", dtype_a.dtype)

dtype_b = torch.tensor([1.0, 2.0, 3.0])
print("浮点数默认类型:", dtype_b.dtype)

# 类型转换
dtype_c = dtype_a.float()
print("int 转 float:", dtype_c.dtype)

dtype_d = dtype_b.long()
print("float 转 int:", dtype_d.dtype)

# 创建时指定类型
dtype_e = torch.ones(3, 3, dtype=torch.float16)
print("指定 float16 类型:", dtype_e.dtype)