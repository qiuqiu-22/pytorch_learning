import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 数据增强
# 在训练的时候对图片进行随机变化，生成更多样本，防止过拟合。
# 随机水平翻转 RandomHorizontalFlip(p=0.5) 50%概率左右翻转
# 随机裁剪 RandomResizedCrop(224) 随机裁剪至224*224
# 颜色抖动 ColorJitter(brightness=0.2) 随机改变亮度、对比度等
# 随机旋转 RandomRotation(degree=15) 随机旋转±15°
# 高斯模糊 GaussianBlur(kernel_size=3) 添加模糊效果

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# StepⅠ. 定义数据增强策略
# 无增强
transform_no_aug = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

# 有增强
transform_with_aug = transforms.Compose([
    transforms.RandomCrop(32, padding=4),           # 随机裁剪，补4圈0
    transforms.RandomHorizontalFlip(p=0.5),         # 50%概率水平翻转
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),  # 颜色抖动
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

# 测试集统一使用标准化
transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
])

# StepⅡ. 加载数据
# 训练集，有增强
train_dataset_aug = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform_with_aug
)

# 训练集，无增强
train_dataset_no_aug = torchvision.datasets.CIFAR10(
    root='./data', train=True, download=True, transform=transform_no_aug
)

# 测试集
test_dataset = torchvision.datasets.CIFAR10(
    root='./data', train=False, download=True, transform=transform_test
)

train_loader_aug = DataLoader(train_dataset_aug, batch_size=64, shuffle=True)
train_loader_no_aug = DataLoader(train_dataset_no_aug, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

print(f"\ntrain_loader_aug: {train_loader_aug}")
print(f"\train_loader_no_aug: {train_loader_no_aug}")
print(f"\test_loader: {test_loader}")

# StepⅢ. 定义简单 CNN 架构
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# StepⅣ. 训练函数
def train_model(train_loader, test_loader, epochs=20, lr=0.001):
    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    train_losses = []
    test_accuracies = []
    
    for epoch in range(epochs):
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
        
        epoch_loss = running_loss / len(train_loader.dataset)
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
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}, Acc: {accuracy:.2f}%")
    
    return train_losses, test_accuracies

# StepⅤ. 分别训练两个模型
losses_no_aug, accs_no_aug = train_model(train_loader_no_aug, test_loader, epochs=20)
losses_aug, accs_aug = train_model(train_loader_aug, test_loader, epochs=20)

# StepⅥ. 可视化对比
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(losses_no_aug, label='无增强', color='red')
plt.plot(losses_aug, label='有增强', color='blue')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('训练损失对比')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(accs_no_aug, label='无增强', color='red')
plt.plot(accs_aug, label='有增强', color='blue')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('测试准确率对比')
plt.legend()

plt.tight_layout()
plt.show()

# StepⅦ. 可视化数据增强效果
def show_augmented_images():
    """展示同一张图片经过增强后的不同版本"""
    # 取一张原始图片
    original_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=False, transform=transforms.ToTensor()
    )
    img, label = original_dataset[0]
    
    # 应用不同的随机增强
    aug_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=1.0),  # 强制翻转
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor()
    ])
    
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for i in range(8):
        # 对同一张图多次应用增强
        img_pil = transforms.ToPILImage()(img)
        img_aug = aug_transform(img_pil)
        
        row = 0 if i < 4 else 1
        col = i % 4
        
        # 反标准化用于显示
        mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
        std = torch.tensor([0.2023, 0.1994, 0.2010]).view(3, 1, 1)
        img_display = img_aug * std + mean
        
        axes[row, col].imshow(img_display.permute(1, 2, 0).numpy())
        axes[row, col].axis('off')
        axes[row, col].set_title(f'增强版本 {i+1}')
    
    plt.suptitle('同一张图片经过不同增强后的效果')
    plt.tight_layout()
    plt.show()

show_augmented_images()