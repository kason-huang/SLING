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

# 导入必要的模块
import torch
import numpy as np

# 导入项目模块
from habitat.config import Config
from habitat_baselines.common.baseline_registry import baseline_registry
from ssl_baselines.config.default import get_config

def main():
    # 创建配置
    print("创建配置...")

    task_config = "configs/tasks/dino_imagenav_gibson.yaml"
    exp_config = "ssl_baselines/config/imagenav/dino_ddppo_imagenav_gibson.yaml"

    # 添加额外的配置选项来避免多进程问题
    opts = [
        "NUM_ENVIRONMENTS", "1",
        "FORCE_TORCH_SINGLE_THREADED", "True",
        "SIMULATOR_GPU_ID", "0",
        "TORCH_GPU_ID", "0",
        "TEST_EPISODE_COUNT", "1",  # 只运行1个episode进行测试
        "WANDB_MODE", "disabled",   # 禁用wandb
        "VIDEO_OPTION", "[]",       # 禁用视频
        "RL.PPO.num_mini_batch", "1",
        "EVAL.USE_CKPT_CONFIG", "True"
    ]

    try:
        config = get_config(exp_config, opts)
        print("✓ 配置创建成功")

        # 修改任务配置路径
        config.TASK_CONFIG = task_config
        config.BASE_TASK_CONFIG_PATH = task_config

        print(f"✓ 配置加载完成")
        print(f"  - NUM_ENVIRONMENTS: {config.NUM_ENVIRONMENTS}")
        print(f"  - FORCE_TORCH_SINGLE_THREADED: {config.FORCE_TORCH_SINGLE_THREADED}")

        # 运行评估
        from run import execute_exp

        print("开始评估...")
        execute_exp(config, "eval")

    except Exception as e:
        print(f"✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()