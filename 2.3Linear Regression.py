import torch
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 在 Autograd 自动微分的基础上，手写一个完整的梯度下降算法，来训练一个模型

# 简单来说，就是有一组分布近似直线的数据点（带有一些噪声），
# 我们需要让计算机自动找到最能描述这些点的直线方程：y = w * x + b

# StepⅠ. 数据准备
print("\n--- 制造数据 ---")
torch.manual_seed(42)  # 固定随机数种子

# 创建 100 个 0 - 10 之间的x值
x_data = torch.rand(100, 1) * 10
print(f"x_data 前5个值: {x_data[:5].reshape(-1)}")

true_w = 2.0
true_b = 1.0

noise = torch.randn(100, 1) * 1.5
y_data = true_w * x_data + true_b + noise
print(f"y_data 前5个值: {y_data[:5].reshape(-1)}")

# StepⅡ. 初始化参数
print("\n--- 初始化参数 ---")
# w 和 b 这两个参数需要计算梯度 -> requires_grad=True
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
print(f"初始猜测: w = {w.item():.4f}, b = {b.item():.4f}")

# StepⅢ. 定义超参数
print("\n--- 设定学习规则 ---")
# learning_rate：每次学习的跨度；epochs：整个学习过程要重复的次数
learning_rate = 0.001
epochs = 100
print(f"学习率: {learning_rate}, 迭代次数: {epochs}")

# StepⅣ. 开始训练
# 这一部分将如下五个步骤重复执行：
# 1. 前向传播：用当前的 w 和 b 计算预测值：y_pred
# 2. 计算损失：计算预测值 y_pred 和真实值 y_data 之间的差距：loss
# 3. 反向传播：调用 loss.backward() 自动微分算出 w 和 b 的梯度
# 4. 更新参数：用计算出来的梯度来更新 w 和 b，让它们计算出来的结果更接近正确答案
# 5. 梯度清零：把这一次循环的梯度清零
print("\n--- 开始训练 ---")
losses = []

for epoch in range(epochs):
    # 1. 前向传播：计算预测值
    y_pred = w * x_data + b

    # 2. 计算损失：使用均方误差
    loss = ((y_pred - y_data) ** 2).mean()
    losses.append(loss.item())

    # 3. 反向传播：自动计算梯度
    loss.backward()

    # 4. 更新参数
    with torch.no_grad():
        w -= learning_rate * w.grad  # w = w - lr * (∂loss/∂w)
        b -= learning_rate * b.grad  # b = b - lr * (∂loss/∂b)
    
    # 5. 梯度清零
    w.grad.zero_()
    b.grad.zero_()

    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1:3d}: Loss = {loss.item():.4f}, w = {w.item():.4f}, b = {b.item():.4f}")
    
print("\n--- 训练完成 ---")
print(f"真实值: w = {true_w}, b = {true_b}")
print(f"训练结果: w = {w.item():.4f}, b = {b.item():.4f}")

# StepⅤ. 训练可视化
print("\n--- 绘制结果图表 ---")
plt.figure(figsize=(12, 5))

# 子图1：散点图（真实数据）和拟合的直线
plt.subplot(1, 2, 1)
plt.scatter(x_data, y_data, alpha=0.6, label='真实数据')
# 注意：绘图时，需要从计算图中分离出 w 和 b 的数值，使用 .detach()
plt.plot(x_data, w.detach() * x_data + b.detach(), 'r-', linewidth=2, label='拟合直线')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.title('线性回归拟合结果')

# 子图2：损失曲线
plt.subplot(1, 2, 2)
plt.plot(losses)
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('损失下降曲线')

plt.tight_layout()
plt.show()