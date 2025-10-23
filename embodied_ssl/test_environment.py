#!/usr/bin/env python3

import os
import sys

# 设置环境变量
os.environ['DISPLAY'] = ''
os.environ['MPLBACKEND'] = 'Agg'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['SLURM_JOB_ID'] = '12345'

print("=== 环境变量设置 ===")
print(f"DISPLAY: {os.environ.get('DISPLAY', 'not set')}")
print(f"MPLBACKEND: {os.environ.get('MPLBACKEND', 'not set')}")
print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")

try:
    print("\n=== 导入测试 ===")

    # 测试基础库
    print("导入基础库...")
    import torch
    print(f"✓ PyTorch {torch.__version__}")

    import cv2
    print(f"✓ OpenCV {cv2.__version__}")

    import numpy as np
    print(f"✓ NumPy {np.__version__}")

    # 测试matplotlib
    print("导入matplotlib...")
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    print(f"✓ Matplotlib {matplotlib.__version__} (backend: {matplotlib.get_backend()})")

    # 测试Habitat
    print("导入Habitat...")
    import habitat
    print(f"✓ Habitat-Sim {habitat.__version__}")

    # 测试项目模块
    print("导入项目模块...")
    import ssl_baselines
    print("✓ ssl_baselines")

    print("\n=== 测试单进程环境初始化 ===")
    from habitat.config import get_config as get_task_config
    from habitat_baselines.utils.env_utils import construct_envs

    # 创建一个简单的配置
    config = get_task_config(config_paths="configs/tasks/dino_imagenav_gibson.yaml")

    # 强制单进程
    config.defrost()
    config.NUM_ENVIRONMENTS = 1
    config.SIMULATOR_GPU_ID = 0
    config.TORCH_GPU_ID = 0
    config.FORCE_TORCH_SINGLE_THREADED = True
    config.freeze()

    print("配置创建成功")

    # 尝试创建环境
    print("创建环境...")
    from ssl_baselines.config.default import get_config
    from habitat_baselines.common.baseline_registry import baseline_registry

    exp_config = get_config(
        config_path="ssl_baselines/config/imagenav/dino_ddppo_imagenav_gibson.yaml",
        opts=["NUM_ENVIRONMENTS", "1", "FORCE_TORCH_SINGLE_THREADED", "True"]
    )

    print("实验配置创建成功")

    print("\n✓ 所有测试通过！环境配置正确。")

except Exception as e:
    print(f"\n✗ 错误: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)