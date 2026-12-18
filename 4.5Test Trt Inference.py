import tensorrt as trt
import numpy as np
import time
import torch

# TensorRT 日志记录器
logger = trt.Logger(trt.Logger.WARNING)

def load_engine(engine_path):
    """加载 TensorRT 引擎"""
    with open(engine_path, "rb") as f:
        engine_bytes = f.read()
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_bytes)
    print(f"✅ 引擎加载成功: {engine_path}")
    return engine

def allocate_buffers(engine, batch_size):
    """
    为推理分配输入和输出的 GPU 显存缓冲区
    """
    inputs = []
    outputs = []
    bindings = []
    stream = trt.Stream()
    
    for binding in engine:
        # 获取绑定名称
        name = binding
        # 获取形状（动态形状需要设置）
        shape = engine.get_binding_shape(binding)
        # 如果是动态维度（-1），用 batch_size 填充
        if -1 in shape:
            shape = tuple([batch_size if dim == -1 else dim for dim in shape])
        
        # 分配 CPU 和 GPU 显存
        host_mem = trt.pytorch.allocate_host_buffer(shape, trt.float32)
        device_mem = trt.pytorch.allocate_device_buffer(shape, trt.float32)
        
        # 记录绑定信息
        bindings.append(int(device_mem))
        
        # 存储输入输出
        if engine.binding_is_input(binding):
            inputs.append({
                'name': name,
                'host': host_mem,
                'device': device_mem,
                'shape': shape
            })
        else:
            outputs.append({
                'name': name,
                'host': host_mem,
                'device': device_mem,
                'shape': shape
            })
    
    return inputs, outputs, bindings, stream

def do_inference(engine, input_data, inputs, outputs, bindings, stream):
    """
    执行推理
    """
    # 将输入数据拷贝到 GPU
    np.copyto(inputs[0]['host'], input_data.ravel())
    
    # 创建执行上下文
    with engine.create_execution_context() as context:
        # 设置动态形状
        for i, inp in enumerate(inputs):
            context.set_binding_shape(i, inp['shape'])
        
        # 将输入从 CPU 拷贝到 GPU
        trt.pytorch.memcpy_host_to_device(inputs[0]['device'], inputs[0]['host'])
        
        # 执行推理
        context.execute_v2(bindings)
        
        # 将输出从 GPU 拷贝回 CPU
        trt.pytorch.memcpy_device_to_host(outputs[0]['host'], outputs[0]['device'])
    
    # 返回输出结果
    output_data = np.array(outputs[0]['host'])
    return output_data

def test_inference():
    engine_path = "./resnet18.engine"
    batch_size = 1
    
    # 1. 加载引擎
    engine = load_engine(engine_path)
    
    # 2. 分配缓冲区
    inputs, outputs, bindings, stream = allocate_buffers(engine, batch_size)
    
    # 3. 创建随机输入数据（模拟一张图片）
    input_data = np.random.randn(batch_size, 3, 224, 224).astype(np.float32)
    
    # 4. 预热
    print("🔥 预热中...")
    for _ in range(5):
        do_inference(engine, input_data, inputs, outputs, bindings, stream)
    
    # 5. 正式测试并计时
    print("⏱️ 开始计时推理...")
    num_iterations = 50
    start_time = time.time()
    
    for _ in range(num_iterations):
        output = do_inference(engine, input_data, inputs, outputs, bindings, stream)
    
    end_time = time.time()
    avg_time = (end_time - start_time) / num_iterations * 1000  # 转换为毫秒
    
    print(f"✅ TensorRT 推理平均耗时: {avg_time:.2f} ms")
    print(f"输出 shape: {output.shape}")
    print(f"输出前5个值: {output[0][:5]}")

if __name__ == "__main__":
    test_inference()