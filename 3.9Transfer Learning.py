import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split, Subset
import matplotlib.pyplot as plt
import numpy as np
import os
from PIL import Image
import zipfile
import requests
from tqdm import tqdm

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# StepⅠ. 数据准备 使用 CIFAR-10 模拟猫狗分类
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

full_dataset = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform
)

cat_indices = [i for i, (_, label) in enumerate(full_dataset) if label == 3]
dog_indices = [i for i, (_, label) in enumerate(full_dataset) if label == 5]

print(f"猫的数量: {len(cat_indices)}")
print(f"狗的数量: {len(dog_indices)}")

N = 500
cat_subset = Subset(full_dataset, cat_indices[:N])
dog_subset = Subset(full_dataset, dog_indices[:N])

class CatDogDataset(torch.utils.data.Dataset):
    def __init__(self, cat_data, dog_data):
        self.data = []
        for img, _ in cat_data:
            self.data.append((img, 0))
        for img, _ in dog_data:
            self.data.append((img, 1))
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

dataset = CatDogDataset(cat_subset, dog_subset)
print(f"总数据集大小: {len(dataset)}")

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

print(f"训练集: {len(train_dataset)} 张")
print(f"验证集: {len(val_dataset)} 张")

# StepⅡ. 创建迁移学习模型
print("\n--- 创建迁移学习模型 ---")

def create_model(num_classes=2, freeze_layers=True):
    # 加载预训练的 ResNet18
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    
    # 冻结所有层（不训练）
    if freeze_layers:
        for param in model.parameters():
            param.requires_grad = False
    
    # 替换最后一层分类头
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )
    
    return model

model = create_model(num_classes=2, freeze_layers=True)
model = model.to(device)

print(model)

# StepⅢ. 定义损失函数和优化器
print("\n--- 定义损失函数和优化器 ---")
criterion = nn.CrossEntropyLoss()
# 只优化最后一层
optimizer = optim.Adam(model.fc.parameters(), lr=0.001, weight_decay=0.0001)

# 学习率调度器：当验证损失不再下降时，学习率减半
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', patience=3, factor=0.5, verbose=True
)

# StepⅣ. 训练模型
print("\n--- 开始训练 ---")

epochs = 30
train_losses = []
val_losses = []
val_accuracies = []
best_acc = 0

for epoch in range(epochs):
    # 训练阶段
    model.train()
    running_loss = 0.0
    
    # 使用 tqdm 显示进度条
    for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}'):
        images, labels = images.to(device), labels.to(device)
        
        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
    
    epoch_train_loss = running_loss / len(train_loader.dataset)
    train_losses.append(epoch_train_loss)
    
    # 验证阶段
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_val_loss = val_loss / len(val_loader.dataset)
    val_losses.append(epoch_val_loss)
    accuracy = 100 * correct / total
    val_accuracies.append(accuracy)
    
    # 更新学习率
    scheduler.step(epoch_val_loss)
    
    # 保存最佳模型
    if accuracy > best_acc:
        best_acc = accuracy
        torch.save(model.state_dict(), '3.9best_cat_dog_model.pth')
    
    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {epoch_train_loss:.4f}, Val Loss: {epoch_val_loss:.4f}, Val Acc: {accuracy:.2f}%")

print(f"\n最佳验证准确率: {best_acc:.2f}%")

# StepⅤ. 可视化训练结果
print("\n--- 可视化训练结果 ---")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 损失曲线
axes[0].plot(train_losses, label='训练损失', color='blue', linewidth=2)
axes[0].plot(val_losses, label='验证损失', color='red', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('损失曲线')
axes[0].legend()
axes[0].grid(True)

# 准确率曲线
axes[1].plot(val_accuracies, label='验证准确率', color='green', linewidth=2)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
axes[1].set_title('准确率曲线')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

