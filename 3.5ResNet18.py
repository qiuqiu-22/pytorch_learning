import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import requests
from io import BytesIO
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# StepⅠ. 加载预训练模型
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"模型运行在: {device}")

# StepⅡ. 定义图像预处理
# ResNet18 要求输入 224x224，并标准化
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])

# StepⅢ. 加载 ImageNet 类别标签
labels_url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
try:
    response = requests.get(labels_url)
    labels = response.text.strip().split('\n')
    print(f"\n加载了 {len(labels)} 个类别标签")
except:
    print(f"\n无法加载标签")
    pass

# StepⅣ. 测试图片推理
def predict_image(image_path_or_url, model, transform, labels, top_k=5):
    if image_path_or_url.startswith('http'):
        response = requests.get(image_path_or_url)
        img = Image.open(BytesIO(response.content)).convert('RGB')
    else:
        img = Image.open(image_path_or_url).convert('RGB')

    # 预处理
    img_tensor = transform(img).unsqueeze(0)
    img_tensor = img_tensor.to(device)

    # 推理
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
    
    # 获取 top-k 预测
    top_probs, top_indices = torch.topk(probabilities, top_k)
    
    # 显示结果
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title('输入图片')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    results = []
    for i in range(top_k):
        label = labels[top_indices[i]]
        prob = top_probs[i].item()
        results.append(f"{label}: {prob:.2%}")
        print(f"  {label}: {prob:.2%}")
    
    plt.barh(range(top_k), top_probs.cpu().numpy())
    plt.yticks(range(top_k), [labels[idx] for idx in top_indices.cpu()])
    plt.xlabel('概率')
    plt.title('预测结果')
    plt.tight_layout()
    plt.show()
    
    return results

# StepⅤ. 测试实例图片
test_url = "https://github.com/pytorch/hub/raw/master/images/dog.jpg"
print(f"预测图片: {test_url}")
try:
    results = predict_image(test_url, model, transform, labels)
except Exception as e:
    print(f"图片加载失败: {e}")
print("\n推理完成!")