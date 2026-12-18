import tensorrt as trt
import numpy as np

# 1. 创建 logger
logger = trt.Logger(trt.Logger.WARNING)

# 2. 创建 builder 和 network
builder = trt.Builder(logger)
network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

# 3. 解析 ONNX 模型
parser = trt.OnnxParser(network, logger)
with open("resnet18.onnx", "rb") as f:
    if not parser.parse(f.read()):
        print("ONNX 解析失败：")
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        exit()

# 4. 创建 builder config
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

# 5. 【关键修正】使用 build_serialized_network
engine_bytes = builder.build_serialized_network(network, config)

if engine_bytes is None:
    print("引擎构建失败")
    exit()

# 6. 反序列化引擎（如果需要）
runtime = trt.Runtime(logger)
engine = runtime.deserialize_cuda_engine(engine_bytes)

# 7. 保存引擎到文件
with open("resnet18.engine", "wb") as f:
    f.write(engine_bytes)

print("TensorRT 引擎构建成功！")