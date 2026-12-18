import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 将卷积和池化结合，在 MNIST 上训练一个 CNN 模型，并于之前 MLP 对比效果。

# StepⅠ. 数据准备
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# StepⅡ. 定义 CNN 网络
class CNN_MNIST(nn.Module):
    def __init__(self):
        super().__init__()
        # 卷积层1:  1通道 -> 32通道, 3x3卷积
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        # 卷积层2: 32通道 -> 64通道, 3x3卷积
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        # 池化层: 2x2 窗口, stride=2
        self.pool = nn.MaxPool2d(2, 2)

        # 全连接层: 64 * 7 * 7 -> 128 -> 10
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        # 输入：(batch, 1, 28, 28)
        x = self.pool(self.relu(self.conv1(x)))  # (batch, 32, 14, 14)
        x = self.pool(self.relu(self.conv2(x)))  # (batch, 64, 7, 7)
        
        x = x.view(x.size(0), -1)  # (batch, 64 * 7 * 7) 语义特征
        x = self.relu(self.fc1(x))  # (batch, 128)
        x = self.dropout(x)
        x = self.fc2(x)  # (batch, 10)
        return x
    
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CNN_MNIST().to(device)
print(model)
for name, param in model.named_parameters():
    print(f"{name}: {param.shape}")

# StepⅢ. 定义损失函数和优化器
# 详细解析可以看2.4
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# StepⅣ. 训练模型
epochs = 5
train_losses = []
test_accuracies = []

for epoch in range(epochs):
    # 训练
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
    
    epoch_loss = running_loss / len(train_dataset)
    train_losses.append(epoch_loss)

    # 测试
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    test_accuracies.append(accuracy)
    print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}, 准确率: {accuracy:.2f}%")
print("训练完成！")

torch.save(model.state_dict(), 'CNN_MNIST.pth')

# StepⅤ. 可视化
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