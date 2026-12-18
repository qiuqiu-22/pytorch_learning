import torch
import torch.nn as nn
import torchvision.models as models
import time
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")
print(f"GPU: {torch.cuda.get_device_name(0)}")

# 混合精度推理 用FP16（半精度浮点数）代替FP32（单精度浮点数）进行计算，在几乎不损失精度的情况下，提升推理速度并减少显存占用。

# Step1. 加载模型
print("1. 加载预训练模型")

# 使用 ResNet18 作为测试模型
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model = model.to(device)
model.eval()

# Step2. 创建测试数据配置
print("\n2. 创建测试数据配置")

batch_sizes = [1, 4, 8, 16, 32, 64, 128]
num_iterations = 200  # 每个 batch size 测试 100 次取平均

# Step3. FP32 推理模式
print("\n3. FP32 推理测试")
fp32_times = []
fp32_memories = []

for bs in batch_sizes:
    # 创建测试数据
    x = torch.randn(bs, 3, 224, 224).to(device)
    
    # 清理显存
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    
    # 记录显存使用
    mem_before = torch.cuda.memory_allocated()
    
    # 预热
    for _ in range(10):
        with torch.no_grad():
            _ = model(x)
    torch.cuda.synchronize()
    
    # 正式测试
    start_time = time.time()
    for _ in range(num_iterations):
        with torch.no_grad():
            _ = model(x)
    torch.cuda.synchronize()
    end_time = time.time()
    
    # 记录结果
    avg_time = (end_time - start_time) / num_iterations * 1000
    fp32_times.append(avg_time)
    
    mem_after = torch.cuda.memory_allocated()
    mem_used = (mem_after - mem_before) / 1e6
    fp32_memories.append(mem_used)
    
    print(f"Batch size {bs:2d}: FP32 平均 {avg_time:.2f} ms, 显存 {mem_used:.2f} MB")
    
    del x
    torch.cuda.empty_cache()

# Step4. 混合精度推理模式
print("\n4. 混合精度推理模式")
fp16_times = []
fp16_memories = []

for bs in batch_sizes:
    # 创建测试数据（FP16）
    x = torch.randn(bs, 3, 224, 224).to(device).half()
    
    # 清理显存
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    
    # 记录显存使用
    mem_before = torch.cuda.memory_allocated()
    
    # 预热
    for _ in range(10):
        with torch.no_grad():
            with torch.amp.autocast(device_type='cuda'):
                _ = model(x.half())
    torch.cuda.synchronize()
    
    # 正式测试
    start_time = time.time()
    for _ in range(num_iterations):
        with torch.no_grad():
            with torch.amp.autocast(device_type='cuda'):
                _ = model(x.half())
    torch.cuda.synchronize()
    end_time = time.time()
    
    # 记录结果
    avg_time = (end_time - start_time) / num_iterations * 1000
    fp16_times.append(avg_time)
    
    mem_after = torch.cuda.memory_allocated()
    mem_used = (mem_after - mem_before) / 1e6
    fp16_memories.append(mem_used)
    
    print(f"Batch size {bs:2d}: FP16 平均 {avg_time:.2f} ms, 显存 {mem_used:.2f} MB")
    
    del x
    torch.cuda.empty_cache()

# Step5. 精度对比
print("\n5. 精度对比")

# 使用单张图片测试精度
test_input = torch.randn(1, 3, 224, 224).to(device)

# FP32 推理
with torch.no_grad():
    output_fp32 = model(test_input)

# FP16 推理
with torch.no_grad():
    with torch.amp.autocast(device_type='cuda'):
        output_fp16 = model(test_input.half())

# 计算差异
diff = torch.abs(output_fp32 - output_fp16.float()).max().item()
print(f"FP32 和 FP16 输出的最大差异: {diff:.6f}")

# Step6. 结果可视化
print("\n6. 可视化对比")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 速度对比
axes[0].plot(batch_sizes, fp32_times, 'o-', label='FP32', color='blue', linewidth=2)
axes[0].plot(batch_sizes, fp16_times, 's-', label='FP16', color='red', linewidth=2)
axes[0].set_xlabel('Batch Size')
axes[0].set_ylabel('推理时间 (ms)')
axes[0].set_title('FP32 vs FP16 推理速度对比')
axes[0].legend()
axes[0].grid(True)

# 显存对比
axes[1].plot(batch_sizes, fp32_memories, 'o-', label='FP32', color='blue', linewidth=2)
axes[1].plot(batch_sizes, fp16_memories, 's-', label='FP16', color='red', linewidth=2)
axes[1].set_xlabel('Batch Size')
axes[1].set_ylabel('显存占用 (MB)')
axes[1].set_title('FP32 vs FP16 显存占用对比')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# Step7. 加速比分析
print("\n7. 加速比分析")

speedups = [fp32 / fp16 for fp32, fp16 in zip(fp32_times, fp16_times)]
avg_speedup = sum(speedups) / len(speedups)

print("各 batch size 加速比:")
for bs, sp in zip(batch_sizes, speedups):
    print(f"  Batch size {bs:2d}: {sp:.2f}x")
print(f"\n平均加速比: {avg_speedup:.2f}x")

# 显存节省
mem_savings = [(fp32 - fp16) / fp32 * 100 for fp32, fp16 in zip(fp32_memories, fp16_memories)]
avg_saving = sum(mem_savings) / len(mem_savings)
print(f"平均显存节省: {avg_saving:.1f}%")