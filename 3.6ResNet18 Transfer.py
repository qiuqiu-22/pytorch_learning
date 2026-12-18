import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ========== 1. 准备数据 ==========
# 假设你的数据目录结构：
# data/
#   train/
#     cats/     (猫的图片)
#     dogs/     (狗的图片)
#   val/
#     cats/
#     dogs/

# 数据预处理
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# 加载数据集（请替换成你的实际路径）
# train_dataset = ImageFolder('data/train', transform=transform)
# val_dataset = ImageFolder('data/val', transform=transform)

# 演示：使用随机数据模拟（实际使用时注释掉）
print("演示模式：使用随机数据模拟训练")
print("实际使用时，请取消注释 ImageFolder 部分，并准备自己的图片数据")

# ========== 2. 加载预训练模型 ==========
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# 冻结所有层（不训练）
for param in model.parameters():
    param.requires_grad = False

# 替换最后一层（分类头）
num_classes = 2  # 猫和狗，共 2 类
model.fc = nn.Linear(model.fc.in_features, num_classes)

# 新加的层需要训练（默认 requires_grad=True）
print(f"原 ResNet18 输出 1000 类，改为 {num_classes} 类")

# 移动到 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# ========== 3. 定义损失函数和优化器 ==========
criterion = nn.CrossEntropyLoss()

# 只优化最后一层（因为前面的层被冻结了）
optimizer = optim.Adam(model.fc.parameters(), lr=0.001)

# 查看可训练参数数量
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())
print(f"总参数: {total_params:,}")
print(f"可训练参数: {trainable_params:,} (仅最后一层)")

# ========== 4. 训练（演示模式） ==========
print("\n--- 演示训练（使用随机数据）---")

# 模拟训练数据（实际使用时删除这部分）
batch_size = 8
dummy_input = torch.randn(batch_size, 3, 224, 224).to(device)
dummy_labels = torch.randint(0, 2, (batch_size,)).to(device)

for epoch in range(5):
    # 前向传播
    outputs = model(dummy_input)
    loss = criterion(outputs, dummy_labels)
    
    # 反向传播
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

print("\n演示完成")
print("实际使用时，请：")
print("1. 准备猫狗图片数据，按目录结构存放")
print("2. 取消注释 ImageFolder 和 DataLoader 部分")
print("3. 用真实数据替换随机数据")

# ========== 5. 保存模型 ==========
torch.save(model.state_dict(), 'cat_dog_classifier.pth')
print("\n模型已保存为 cat_dog_classifier.pth")

# ========== 6. 加载模型进行推理 ==========
def predict_image(image_path, model, transform):
    """对单张图片进行预测"""
    from PIL import Image
    import matplotlib.pyplot as plt
    
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    
    model.eval()
    with torch.no_grad():
        output = model(img_tensor)
        prob = torch.nn.functional.softmax(output[0], dim=0)
        pred_class = torch.argmax(prob).item()
    
    class_names = ['猫', '狗']
    print(f"预测结果: {class_names[pred_class]} (置信度: {prob[pred_class].item():.2%})")
    
    plt.imshow(img)
    plt.title(f"预测: {class_names[pred_class]}")
    plt.axis('off')
    plt.show()

print("\n推理示例函数已定义：predict_image('你的图片路径', model, transform)")