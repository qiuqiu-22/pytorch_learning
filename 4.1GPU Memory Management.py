import torch
import torch.nn as nn
import time

# 显存监控基础
print("1. 显存监控基础")

# 检查 GPU 是否可用
if not torch.cuda.is_available():
    print("CUDA 不可用，请检查 GPU 驱动")
    exit()

device = torch.device("cuda")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"总显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

# 显存占用试验
print("2. 显存占用实验")
def show_memory(msg):
    print(f"\n{msg}")
    print(f"  已分配: {torch.cuda.memory_allocated() / 1e6:.2f} MB")
    print(f"  已缓存: {torch.cuda.memory_reserved() / 1e6:.2f} MB")

# 实验 创建不同大小的 Tensor
show_memory("初始状态")

# 创建 1000x1000 的矩阵（约 4MB）
a = torch.randn(1000, 1000, device=device)
show_memory("创建 1000x1000 矩阵后")

# 创建更大的矩阵 5000x5000（约 100MB）
b = torch.randn(5000, 5000, device=device)
show_memory("创建 5000x5000 矩阵后")

# 创建超大矩阵 10000x10000（约 400MB）
c = torch.randn(10000, 10000, device=device)
show_memory("创建 10000x10000 矩阵后")

# 释放显存
print("3. 释放显存")
del a
del b
show_memory("删除 a 和 b 后")

# 强制释放未使用的缓存
torch.cuda.empty_cache()
show_memory("调用 empty_cache() 后")

# 删除最后一个大变量
del c
torch.cuda.empty_cache()
show_memory("删除 c 并 empty_cache 后")

# 模型显存占用
print("4. 模型显存占用")
# 创建一个简单的 CNN
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)  # 添加池化层
        self.fc = nn.Linear(128 * 56 * 56, 10)  # 224→112→56
    
    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))  # 池化
        x = self.pool(torch.relu(self.conv2(x)))  # 池化
        x = x.view(x.size(0), -1)
        return self.fc(x)

model = SimpleCNN().to(device)
show_memory("加载模型后")

# 计算模型参数显存
param_size = sum(p.numel() * p.element_size() for p in model.parameters())
print(f"模型参数显存: {param_size / 1e6:.2f} MB")

# 训练时的显存变化
print("5. 训练时显存变化")
# 创建随机数据
batch_size = 32
x = torch.randn(batch_size, 3, 224, 224).to(device)
y = torch.randint(0, 10, (batch_size,)).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

show_memory("训练前")

# 前向传播
output = model(x)
loss = criterion(output, y)
show_memory("前向传播后")

# 反向传播
loss.backward()
show_memory("反向传播后（梯度已计算）")

# 更新参数
optimizer.step()
show_memory("更新参数后")

# 清零梯度
optimizer.zero_grad()
show_memory("梯度清零后")

# 不同 batch size 的显存占用
print("6. 不同 batch size 的显存占用")
model.eval()
batch_sizes = [1, 8, 16, 32, 64, 128]

for bs in batch_sizes:
    # 清理显存
    torch.cuda.empty_cache()
    
    # 创建测试数据
    test_x = torch.randn(bs, 3, 224, 224).to(device)
    
    # 记录分配前的显存
    mem_before = torch.cuda.memory_allocated()
    
    with torch.no_grad():
        _ = model(test_x)
    
    # 记录分配后的显存
    mem_after = torch.cuda.memory_allocated()
    mem_used = (mem_after - mem_before) / 1e6
    
    print(f"Batch size {bs:3d}: 占用显存 {mem_used:.2f} MB")
    
    # 删除测试数据
    del test_x

# 显存溢出模拟
print("7. 显存溢出模拟")
def test_max_batch_size():
    model.eval()
    
    # 二分查找最大 batch size
    low, high = 1, 512
    best = 1
    
    while low <= high:
        mid = (low + high) // 2
        torch.cuda.empty_cache()
        
        try:
            test_x = torch.randn(mid, 3, 224, 224).to(device)
            with torch.no_grad():
                _ = model(test_x)
            del test_x
            best = mid
            low = mid + 1
            print(f"Batch size {mid}: ✓ 成功")
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f"Batch size {mid}: ✗ 显存不足")
                high = mid - 1
                torch.cuda.empty_cache()
            else:
                raise e
    
    print(f"\n当前模型最大 batch size: {best}")
    return best

# 运行测试（注意：会占用一些时间）
print("测试模型最大 batch size...")
max_bs = test_max_batch_size()

# 显存分析报告
print("9. 显存分析报告")
print(torch.cuda.memory_summary())