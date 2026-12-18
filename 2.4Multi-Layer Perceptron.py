import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 搭建并训练一个 多层感知机 MLP 神经网络，与 2.3 线性回归的区别是从 一条直线 变成 一张网络。
# 让神经网络识别手写数字 MNIST 数据集

# StepⅠ. 数据准备
print("\n--- 准备数据 ---")
# 定义数据预处理：转换为 Tensor，并标准化到 [-1, 1] 区间
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# 下载训练集和测试集
train_dataset = datasets.MNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)
test_dataset = datasets.MNIST(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

# 创建 DataLoader，自动分批、打乱数据
batch_size = 64
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

print(f"训练集大小: {len(train_dataset)} 张图片")
print(f"测试集大小: {len(test_dataset)} 张图片")
print(f"每个 batch 包含 {batch_size} 张图片")

# StepⅡ. 定义 MLP 网络结构
# 定义一个简单的三层全连接网络：输入层（784）-> 隐藏层（128）-> 隐藏层（64）-> 输出层（10）
print("\n--- 定义网络结构 ---")

class MLP(nn.Module):
    # 定义网络
    def __init__(self):
        super().__init__()
        # 全连接层 nn.Linear(input, output) -> output = input @ weight.T + bias
        self.fc1 = nn.Linear(28*28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)
        # 激活函数 ReLU(x) = max(0, x)
        self.relu = nn.ReLU()
    
    # 定义数据路径
    def forward(self, x):
        # 将图片展平： (batch, 1, 28, 28) -> (batch, 784)
        x = x.view(x.size(0), -1)
        # 前向传播流程
        x = self.relu(self.fc1(x))  # 等式左侧 (64, 128)；等式右侧 (64, 784)
        x = self.relu(self.fc2(x))  # 等式左侧 (64, 64)；等式右侧 (64, 128)
        x = self.fc3(x)  # 等式左侧 (64, 10)；等式右侧 (64, 64)
        return x

# 实例化网络
model = MLP()
print(model)

# 把网络移动到 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"模型运行在: {device}")

# StepⅢ. 定义损失函数和优化器
print("\n--- 定义损失和优化器 ---")
# 分类问题 -> Softmax -> 交叉熵损失
# Softmax：将最终的分数转换为概率 Softmax(Z_i) = e^(Z_i) / Σ e^(Z_j)
# 交叉熵损失，将真实标签转换为 One-hot 编码 CrossEntropy = -log(预测概率[真实类别])
criterion = nn.CrossEntropyLoss()

# 优化器：使用随机梯度下降（SGD），学习率 0.01
optimizer = optim.SGD(model.parameters(), lr=0.01)
print(f"损失函数: {criterion.__class__.__name__}")
print(f"优化器: {optimizer.__class__.__name__}, 学习率: {optimizer.param_groups[0]['lr']}")

# StepⅣ. 训练模型
print("\n--- 开始训练 ---")
epochs = 10
train_losses = []
test_accuracies = []

for epoch in range(epochs):
    # 训练阶段
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        # 将数据移到 GPU
        # images: (64, 1, 28, 28)
        # labels: (64,)
        images, labels = images.to(device), labels.to(device)
        # 1. 前向传播
        # outputs: (64, 10)
        outputs = model(images)        
        # 2. 计算损失
        loss = criterion(outputs, labels)        
        # 3. 反向传播（清空旧梯度 + 计算新梯度）
        optimizer.zero_grad()
        loss.backward()        
        # 4. 更新参数
        optimizer.step()        
        running_loss += loss.item() * images.size(0)
    
    epoch_loss = running_loss / len(train_dataset)
    train_losses.append(epoch_loss)

    # 测试阶段
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    test_accuracies.append(accuracy)    
    print(f"Epoch [{epoch+1}/{epochs}] - Loss: {epoch_loss:.4f}, 测试准确率: {accuracy:.2f}%")

print("训练完成！")

# StepⅤ. 可视化
print("\n--- 绘制训练曲线 ---")
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(train_losses)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('训练损失下降曲线')

plt.subplot(1, 2, 2)
plt.plot(test_accuracies)
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('测试集准确率')

plt.tight_layout()
plt.show()