# SLING 数据集分析报告

## 📁 数据集目录结构

```
embodied_ssl/data/datasets/pointnav/gibson/v1/
├── gibson_curved_nrns/          # Gibson 弯曲路径 NRNS 数据集
│   ├── gibson_curved_nrns.json.gz
│   └── gibson_curved_nrns.json
├── gibson_straight_nrns/        # Gibson 直线路径 NRNS 数据集
│   └── gibson_straight_nrns.json.gz
├── matterport_curved_nrns/      # MatterPort 弯曲路径 NRNS 数据集
│   └── matterport_curved_nrns.json.gz
├── matterport_straight_nrns/    # MatterPort 直线路径 NRNS 数据集
│   └── matterport_straight_nrns.json.gz
└── nrns/                        # NRNS 基础数据集
    ├── nrns.json.gz
    ├── test_easy.json.gz
    ├── test_medium.json.gz
    └── test_hard.json.gz
```

## 📊 数据集格式与内容

### 数据格式
- **格式**: JSON 格式，gzip 压缩
- **类型**: PointNav (Point-to-Point Navigation) 任务数据

### 核心结构
```json
{
  "episodes": [
    {
      "scene_id": "data/scene_datasets/gibson/Cantwell.glb",
      "episode_id": 0,
      "start_position": [x, y, z],
      "start_rotation": [w, x, y, z],
      "goals": [
        {
          "position": [x, y, z],
          "rotation": [w, x, y, z]
        }
      ],
      "info": {
        "geodesic_distance": 3.49,
        "difficulty": "medium"
      },
      "shortest_paths": null,
      "start_room": null
    }
  ]
}
```

### 数据集规模
| 数据集名称 | Episodes 数量 | 环境类型 | 路径类型 |
|-----------|---------------|----------|----------|
| gibson_curved_nrns | 3000 | Gibson | 弯曲路径 |
| gibson_straight_nrns | 2806 | Gibson | 直线路径 |
| matterport_curved_nrns | 3000 | MatterPort | 弯曲路径 |
| matterport_straight_nrns | ~3000 | MatterPort | 直线路径 |

### 示例数据解析
```python
# 从 gibson_curved_nrns 数据集中提取的示例
{
  "scene_id": "data/scene_datasets/gibson/Cantwell.glb",
  "episode_id": 0,
  "start_position": [-12.651577949523926, 0.15825189650058746, -1.5766382217407227],
  "start_rotation": [0, 0.8495437759703287, 0, 0.5275181254801354],
  "goals": [
    {
      "position": [-10.8657808303833, 0.15825189650058746, -4.4901628494262695],
      "rotation": [0.0, -0.16225695610046387, 0.0, 0.9867485761642456]
    }
  ],
  "info": {
    "geodesic_distance": 3.497663974761963,
    "difficulty": "medium"
  }
}
```

## 🎯 数据集在项目中的作用

### 1. 任务类型定义
- **核心任务**: PointNav (Point-to-Point Navigation)
- **目标**: 智能体需要从起点导航到目标点
- **感知方式**: 使用视觉传感器（RGB + Depth）进行环境感知
- **算法集成**: 集成 SLING 算法进行高效导航

### 2. 训练与评估分离策略
- **训练集**: 使用标准的 Gibson/MP3D PointNav 数据集
- **评估集**: 使用专门的 NRNS (Navigation Reward for Non-Shortcut) 数据集
- **目的**: 避免过拟合，测试算法泛化能力

### 3. NRNS 特殊设计理念
- **Curved NRNS**: 弯曲路径设计，避免智能体学习走捷径的偏差
- **Straight NRNS**: 直线路径测试，评估基本导航能力
- **难度分级**:
  - easy: 简单导航任务
  - medium: 中等复杂度
  - hard: 高难度导航挑战

### 4. 跨数据集泛化测试
- **Gibson 环境**: 真实室内场景的 3D 重建
- **MatterPort (MP3D) 环境**: 不同风格和布局的室内场景
- **测试目标**: 验证算法在不同环境间的泛化能力

## 🔧 使用方式

### 1. 配置文件指定
```yaml
# configs/tasks/dino_imagenav_gibson.yaml
DATASET:
  TYPE: PointNav-v1
  SPLIT: train  # 或具体的评估数据集名如 "gibson_curved_nrns"
  DIFFICULTY: easy
  DATA_PATH: data/datasets/pointnav/gibson/v1/{split}/{split}.json.gz
```

### 2. 运行脚本调用
```bash
# run_ovrl.sh 中的数据集循环逻辑
for VAL_SPLIT in "gibson_curved_nrns" "gibson_straight_nrns"
do
    for DIFFICULTY in "easy" "medium" "hard"
    do
        run_training 0  # 执行训练/评估
    done
done
```

### 3. SLING 算法集成参数
- **起点和目标视觉信息**: 提供 RGB 图像作为导航参考
- **多视角传感器支持**: 配置 RGB 和 Depth 传感器
- **性能指标计算**:
  - SPL (Success weighted by Path Length)
  - SOFT_SPL
  - Success Rate

### 4. 评估流程
```python
# 训练函数中的数据集配置
CMD_EVAL_OPTS="${CMD_COMMON_OPTS} \
    EVAL.SPLIT ${VAL_SPLIT} \
    TASK_CONFIG.DATASET.CONTENT_SCENES [\"*\"] \
    TEST_EPISODE_COUNT ${TEST_EPISODE_COUNT} \
    TASK_CONFIG.DATASET.DIFFICULTY ${DIFFICULTY} \
    TASK_CONFIG.DATASET.DATA_PATH ${REPO_PATH}/data/datasets/pointnav/${ENVIRONMENT}/v1/${VAL_SPLIT}/${VAL_SPLIT}.json.gz"
```

## 📈 项目意义与应用价值

### 1. 算法性能评估
- **主要目标**: 测试 SLING + OVRL/DDPPO 算法的导航效果
- **评估维度**: 成功率、路径效率、时间消耗
- **对比基准**: 与其他视觉导航算法进行公平比较

### 2. 泛化能力验证
- **跨场景测试**: 在不同的室内环境中验证算法鲁棒性
- **跨数据集验证**: 测试算法对未知环境的适应能力
- **难度递进**: 从简单到复杂的导航任务挑战

### 3. 消融研究支持
- **路径类型对比**: curved vs straight 路径的导航难度分析
- **环境因素研究**: 不同场景特征对导航性能的影响
- **传感器配置评估**: 多传感器融合的有效性验证

### 4. 学术研究价值
- **标准化评测**: 提供统一的视觉导航评估基准
- **可重现性**: 开放数据集支持结果验证和对比
- **算法改进**: 为新一代导航算法提供训练和测试平台

## 🔍 技术细节

### 数据预处理
- **场景格式**: .glb 3D 场景文件
- **坐标系统**: 右手坐标系，Y 轴向上
- **旋转表示**: 四元数 [w, x, y, z] 格式
- **路径规划**: 预计算的测地线路径

### 性能优化
- **数据压缩**: gzip 压缩减少存储空间
- **内存管理**: 按需加载 episode 数据
- **并行处理**: 支持多环境并行评估

### 质量保证
- **数据验证**: 场景文件完整性检查
- **路径验证**: 起点到终点的可达性验证
- **难度标准化**: 一致的难度评估标准

---

*此分析报告基于 SLING 项目中的数据集配置和使用方式整理而成，为理解和应用该数据集提供了全面的参考。*