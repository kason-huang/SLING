#!/usr/bin/env python3

import os
import sys

# 设置环境变量
os.environ["HABITAT_ENV_MP_START_METHOD"] = "spawn"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

# 切换到正确的工作目录
os.chdir('/root/workspace/lab/SLING/embodied_ssl')

# 添加路径
sys.path.insert(0, '/root/workspace/lab/SLING/src')

# 尝试直接运行原始代码
print("准备运行环境测试...")

def test_env_init():
    """测试环境初始化"""
    print("开始测试环境初始化...")

    try:
        # 创建简单的配置
        config = habitat.get_config(
            config_path="configs/tasks/dino_imagenav_gibson.yaml"
        )

        # 设置基本参数
        config.SIMULATOR.SCENE = "/root/workspace/lab/SLING/embodied_ssl/data/scene_datasets/gibson/Denmark.glb"
        config.NUM_ENVIRONMENTS = 1

        print(f"配置创建成功，场景: {config.SIMULATOR.SCENE}")

        # 尝试创建环境
        print("正在创建环境...")
        envs = construct_envs(
            config,
            baseline_registry.get_env(config.ENV_NAME),
            workers_ignore_signals=True,
        )

        print(f"环境创建成功！环境数量: {len(envs)}")

        # 清理
        envs.close()
        print("环境清理完成")

        return True

    except Exception as e:
        print(f"环境初始化失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_env_init()
    if success:
        print("✅ 环境初始化测试通过！")
    else:
        print("❌ 环境初始化测试失败！")