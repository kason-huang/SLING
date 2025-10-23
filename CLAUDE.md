# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

This repository contains the implementation of SLING (Last-Mile Embodied Visual Navigation) with OVRL-GD and DDPPO-GD exploration methods. The codebase is built on top of Habitat-Lab and uses reinforcement learning for visual navigation tasks in 3D environments.

## Project Structure

The repository consists of two main components:

1. **embodied_ssl/** - Main SLING implementation with:
   - `ssl_baselines/` - RL algorithms (PPO, DDPPO) and SSL baselines
   - `configs/` - Configuration files for tasks and experiments
   - `sbatch_scripts/` - SLURM scripts for running experiments
   - `run.py` - Main entry point for training/evaluation

2. **habitat-lab/** - Modified version of Habitat-Lab framework:
   - Core simulation environment and task definitions
   - RL baselines and training utilities
   - Dataset loaders for Gibson and MP3D environments

## Installation and Setup

### Environment Setup
```bash
conda create -n habitat python=3.7 cmake=3.14.0
conda activate habitat
conda install habitat-sim=0.2.1 withbullet headless -c conda-forge -c aihabitat
```

### Habitat-Lab Installation
```bash
cd habitat-lab
pip install -r requirements.txt
python setup.py develop --all
```

### Python Path
Add the src folder to PYTHONPATH:
```bash
export PYTHONPATH=${PYTHONPATH}:/path/to/src/folder/
```

### Download Required Files
```bash
gdown 1OfJ3fMo7II1lNUZs743zalBMSV71JeDC && unzip checkpoint.zip
gdown 1KJ0XHLlg9CxgPBG7OAM1c8L9ZG4AKzxv && unzip data.zip
gdown 1bR4bH7-OrDqo7TItwBcg4BS0Ls08Z1vl && unzip models.zip
```

## Common Commands

### Running Experiments

**OVRL-GD Evaluation:**
```bash
./sbatch_scripts/run_ovrl.sh
```

**DDPPO-GD Evaluation:**
```bash
./sbatch_scripts/run_ddppo.sh
```

**Manual Training/Evaluation:**
```bash
python run.py --run-type train --exp-config ssl_baselines/config/imagenav/dino_ddppo_imagenav_gibson.yaml
python run.py --run-type eval --exp-config ssl_baselines/config/imagenav/dino_ddppo_imagenav_gibson.yaml [additional opts]
```

### Configuration

Key configuration files:
- `embodied_ssl/configs/tasks/dino_imagenav_gibson.yaml` - Task configuration
- `embodied_ssl/ssl_baselines/config/imagenav/dino_ddppo_imagenav_gibson.yaml` - RL algorithm configuration

Modify `REPO_PATH` in `sbatch_scripts/run_script.sh` to point to your installation directory.

## Architecture

### Core Components

1. **SLING Navigation Policy**: Combines visual goal-directed navigation with local obstacle avoidance
2. **OVRL Integration**: Uses pre-trained visual representations from OVRL for goal encoding
3. **DDPPO Training**: Distributed PPO implementation for policy learning
4. **Multi-View Sensing**: 360-degree visual perception using multiple RGB/depth sensors

### Key Files

- `embodied_ssl/run.py` - Main experiment runner
- `embodied_ssl/ssl_baselines/rl/ddppo/algo/ddppo.py` - DDPPO algorithm implementation
- `embodied_ssl/ssl_baselines/rl/ddppo/policy/` - Policy network definitions
- `embodied_ssl/sbatch_scripts/training_function.sh` - Experiment execution logic

### Data Flow

1. Environment provides RGB/depth observations and goal images
2. Visual encoders process observations using ResNet backbones
3. Policy network generates navigation actions
4. SLING components handle high-level planning and local navigation
5. Training uses PPO with distributed data collection

## Experiment Variations

- **nrns branch**: Contains SLING + NRNS-GD/Straight-GD implementations
- **hqk-dev branch** (current): OVRL-GD and DDPPO-GD implementations

## Datasets

The codebase supports Gibson and MP3D datasets for visual navigation:
- Gibson train/val scenes for evaluation
- MP3D scenes for cross-dataset testing
- PointNav datasets with easy/medium/hard difficulty splits