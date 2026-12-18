import torch
import torchvision.models as models
import time
import numpy as np
import tensorrt as trt

def benchmark_pytorch(batch_size, num_iterations=100):
    """测试 PyTorch 的推理性能"""
    device = torch.device("cuda")
    model = models.resnet18().to(device)
    model.eval()
    
    # 创建随机输入
    input_data = torch.randn(batch_size, 3, 224, 224).to(device)
    
    # 预热
    for _ in range(10):
        with torch.no_grad():
            _ = model(input_data)
    torch.cuda.synchronize()
    
    # 正式测试
    start_time = time.time()
    for _ in range(num_iterations):
        with torch.no_grad():
            _ = model(input_data)
    torch.cuda.synchronize()
    end_time = time.time()
    
    avg_time = (end_time - start_time) / num_iterations * 1000
    return avg_time

def benchmark_tensorrt(engine_path, batch_size, num_iterations=100):
    """测试 TensorRT 的推理性能"""
    # 加载引擎
    with open(engine_path, "rb") as f:
        engine_bytes = f.read()
    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_bytes)
    
    # 创建输入数据
    input_data = np.random.randn(batch_size, 3, 224, 224).astype(np.float32)
    
    # 创建上下文
    with engine.create_execution_context() as context:
        input_name = engine.get_tensor_name(0)
        output_name = engine.get_tensor_name(1)
        context.set_input_shape(input_name, input_data.shape)
        
        # 分配显存
        input_mem = trt.DMA(input_data, input_name)
        output_mem = trt.DMA(np.empty(context.get_tensor_shape(output_name), dtype=np.float32), output_name)
        
        # 预热
        for _ in range(10):
            context.execute_async_v3(stream_ptr=0)
        
        # 正式测试
        start_time = time.time()
        for _ in range(num_iterations):
            context.execute_async_v3(stream_ptr=0)
        end_time = time.time()
        
        avg_time = (end_time - start_time) / num_iterations * 1000
        return avg_time

if __name__ == "__main__":
    batch_size = 1
    engine_path = "./resnet18.engine"
    
    # 运行测试
    print("正在测试 PyTorch 推理性能...")
    pytorch_time = benchmark_pytorch(batch_size)
    print(f"PyTorch 平均推理耗时: {pytorch_time:.2f} ms")
    
    print("正在测试 TensorRT 推理性能...")
    tensorrt_time = benchmark_tensorrt(engine_path, batch_size)
    print(f"TensorRT 平均推理耗时: {tensorrt_time:.2f} ms")
    
    # 计算加速比
    speedup = pytorch_time / tensorrt_time
    print(f"TensorRT 加速比: {speedup:.2f}x")