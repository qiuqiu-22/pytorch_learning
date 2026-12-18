import torch
import torch.nn as nn
import torchvision.models as models
import onnx
import onnxruntime as ort
import numpy as np
import time
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

# ONNX - Open Neural Network Exchange 是一种开放的模型格式，可以在不同框架之间迁移模型。
# 框架互通：PyTorch -> ONNX -> TensorFlow/TensorRT/...
# 同时 ONNX Runtime 可以加速推理

# Step1. 加载模型
print("1. 加载 PyTorch 模型")

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model = model.to(device)
model.eval()

# Step2. 导出 ONNX
print("\n2. 导出 ONNX 模型")

# 创建 dummy 输入
dummy_input = torch.randn(1, 3, 224, 224).to(device)

# 导出 ONNX
onnx_file = "resnet18.onnx"
torch.onnx.export(
    model,                      # PyTorch 模型
    dummy_input,                # 示例输入
    onnx_file,                  # 输出文件名
    input_names=['input'],      # 输入名称
    output_names=['output'],    # 输出名称
    dynamic_axes={              # 动态维度（batch 可变）
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    },
    opset_version=11            # ONNX 算子版本
)

# Step3. 验证 ONNX 模型
print("\n3. 验证 ONNX 模型")

# 加载并检查 ONNX 模型
onnx_model = onnx.load(onnx_file)
onnx.checker.check_model(onnx_model)

# 打印模型信息
print(f"ONNX 模型版本: {onnx_model.ir_version}")
print(f"生产者: {onnx_model.producer_name}")
print(f"图名称: {onnx_model.graph.name}")

# 打印输入输出信息
print("\n模型输入:")
for inp in onnx_model.graph.input:
    print(f"  {inp.name}: {inp.type}")

print("\n模型输出:")
for out in onnx_model.graph.output:
    print(f"  {out.name}: {out.type}")

# Step4. ONNX Runtime 推理
print("\n4. ONNX Runtime 推理测试")

# 创建 ONNX Runtime 推理会话
ort_session = ort.InferenceSession(onnx_file, providers=['CUDAExecutionProvider'])
print(f"ort_session.get_providers: {ort_session.get_providers()}")

# 准备测试数据
batch_sizes = [1, 8, 16, 32, 64]
num_iterations = 100

pytorch_times = []
onnx_times = []

for bs in batch_sizes:
    # 创建测试数据
    x = torch.randn(bs, 3, 224, 224).to(device)
    x_numpy = x.cpu().numpy()
    
    # ===== PyTorch 推理 =====
    torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        for _ in range(num_iterations):
            _ = model(x)
    torch.cuda.synchronize()
    pytorch_time = (time.time() - start) / num_iterations * 1000
    pytorch_times.append(pytorch_time)
    
    # ===== ONNX Runtime 推理 =====
    # 转换为 numpy（ONNX Runtime 需要 CPU 输入）
    x_cpu = x.cpu().numpy()
    
    start = time.time()
    for _ in range(num_iterations):
        ort_outputs = ort_session.run(['output'], {'input': x_cpu})
    onnx_time = (time.time() - start) / num_iterations * 1000
    onnx_times.append(onnx_time)
    
    print(f"Batch size {bs:2d}: PyTorch {pytorch_time:.2f}ms, ONNX {onnx_time:.2f}ms, 加速 {pytorch_time/onnx_time:.2f}x")

# Step5. 精度验证
print("\n5. 精度验证")

# 单张图片测试
test_input = torch.randn(1, 3, 224, 224).to(device)

# PyTorch 输出
with torch.no_grad():
    pytorch_output = model(test_input).cpu().numpy()

# ONNX Runtime 输出
onnx_output = ort_session.run(['output'], {'input': test_input.cpu().numpy()})[0]

# 计算差异
max_diff = np.abs(pytorch_output - onnx_output).max()
mean_diff = np.abs(pytorch_output - onnx_output).mean()

print(f"PyTorch 输出前5个值: {pytorch_output[0, :5]}")
print(f"ONNX 输出前5个值: {onnx_output[0, :5]}")
print(f"\n最大差异: {max_diff:.6f}")
print(f"平均差异: {mean_diff:.6f}")

# Step6. 可视化对比
print("\n6. 可视化对比")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 速度对比
axes[0].plot(batch_sizes, pytorch_times, 'o-', label='PyTorch', color='blue', linewidth=2)
axes[0].plot(batch_sizes, onnx_times, 's-', label='ONNX Runtime', color='red', linewidth=2)
axes[0].set_xlabel('Batch Size')
axes[0].set_ylabel('推理时间 (ms)')
axes[0].set_title('PyTorch vs ONNX Runtime 推理速度对比')
axes[0].legend()
axes[0].grid(True)

# 加速比
speedups = [p / o for p, o in zip(pytorch_times, onnx_times)]
axes[1].plot(batch_sizes, speedups, 'd-', label='加速比', color='green', linewidth=2)
axes[1].axhline(y=1.0, color='gray', linestyle='--', label='基线 (1x)')
axes[1].set_xlabel('Batch Size')
axes[1].set_ylabel('加速比')
axes[1].set_title('ONNX Runtime 加速比 (越高越好)')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()