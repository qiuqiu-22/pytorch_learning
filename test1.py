import torch
import time

# 初识：PyTorch - 对比CPU和GPU运算在时间上的差异

# 首先获取GPU的相关基本信息
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU name: {torch.cuda.get_device_name(0)}")
print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
print(f"GPU device capability: {torch.cuda.get_device_capability(0)}")

# 简单的矩阵乘法测试
size = 5000
print(f"\nRunning {size}x{size} matrix multiplication...")

# 调用CPU进行矩阵乘法
a_cpu = torch.randn(size, size)
b_cpu = torch.randn(size, size)
start = time.time()
c_cpu = torch.mm(a_cpu, b_cpu)
print(f"CPU time: {time.time() - start:.4f}s")

# 调用GPU进行举证乘法
a_gpu = torch.randn(size, size).cuda()
b_gpu = torch.randn(size, size).cuda()
torch.cuda.synchronize()
start = time.time()
c_gpu = torch.mm(a_gpu, b_gpu)
torch.cuda.synchronize()
print(f"GPU time: {time.time() - start:.4f}s")