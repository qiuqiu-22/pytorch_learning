import torch
import matplotlib.pyplot as plt

# 学习 Autograd 自动微分机制

# Ⅰ. 一元函数求导
print("\n--- 一元函数求导 ---")
# 创建一个需要追踪梯度的 Tensor
x = torch.tensor(2.0, requires_grad=True)
print(f"x = {x}, requires_grad = {x.requires_grad}")
# 定义函数 y = x^2
y = x ** 2
print(f"y = x^2 = {y}")
# 计算导数 dy/dx
y.backward()
print(f"dy/dx at x=2: {x.grad}")  # dy/dx = 2x，x = 2 -> x.grad = 4

# Ⅱ. 多变量函数求偏导
print("\n--- 多变量函数求偏导 ---")
# 创建多个需要梯度的变量
multi_x = torch.tensor(1.0, requires_grad=True)
multi_y = torch.tensor(2.0, requires_grad=True)
multi_z = torch.tensor(3.0, requires_grad=True)
# 定义一个函数 f = x^2 + 2y + z^3
f = multi_x**2 + 2*multi_y + multi_z**3
print(f"f = {f}")
f.backward()
print(f"∂f/∂x = {multi_x.grad}")  # 2*x = 2.0
print(f"∂f/∂y = {multi_y.grad}")  # 2 = 2.0
print(f"∂f/∂z = {multi_z.grad}")  # 3*z^2 = 27.0

# Ⅲ. 梯度累计与清零
print("\n--- 梯度累积与清零 ---")
x = torch.tensor(2.0, requires_grad=True)

# 第一次计算
y = x ** 2
y.backward()
print(f"第一次 backward 后，梯度: {x.grad}")  # 4.0

# 第二次计算（不清零，梯度会累加！）
z = x ** 3
z.backward()
print(f"第二次 backward 后，梯度: {x.grad}")  # 4.0 + 12.0 = 16.0

# 手动清零梯度
x.grad.zero_()
print(f"清零后: {x.grad}")

# 再次计算
w = x ** 4
w.backward()
print(f"清零后再 backward: {x.grad}")  # 32.0 (4*2^3)

# Ⅳ. 停止梯度追踪
print("\n--- 停止梯度追踪 ---")
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2

# 方法1：detach() - 创建一个不需要梯度的新 Tensor 针对单个张量
z = y.detach()
print(f"y.requires_grad = {y.requires_grad}")
print(f"z.requires_grad = {z.requires_grad}")

# 方法2：with torch.no_grad() 上下文 针对代码块
with torch.no_grad():
    w = x ** 3
    print(f"w.requires_grad = {w.requires_grad}")