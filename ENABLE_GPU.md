# Enable GPU Support for PPO Training

## Current Status
Your PyTorch installation does NOT have CUDA support. Training is running on CPU.

## To Enable GPU (96GB VRAM)

### Step 1: Uninstall Current PyTorch
```bash
pip uninstall torch torchvision torchaudio
```

### Step 2: Install PyTorch with CUDA 12.8
```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

### Step 3: Verify GPU is Detected
```bash
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

You should see:
```
CUDA Available: True
GPU: NVIDIA Blackwell GPU (or your GPU name)
```

### Step 4: Re-run Training
```bash
python advanced_train.py
```

## Expected Speedup

With GPU enabled:
- **GridWorld**: 5-8 min → **2-3 min** (2-3x faster)
- **LunarLander**: 10-15 min → **4-6 min** (2-3x faster)
- **Acrobot**: 8-12 min → **3-5 min** (2-3x faster)

**Total training time**: 30-40 min → **10-15 min**

## VRAM Usage

Current settings will use approximately:
- **GridWorld**: ~500 MB
- **LunarLander**: ~800 MB
- **Acrobot**: ~600 MB

To use more of your 96GB VRAM (for faster training):

### Option 1: Increase Batch Size
Edit `advanced_train.py`, change `update_timestep`:
```python
# From:
update_timestep=2000  # GridWorld
update_timestep=4000  # Others

# To:
update_timestep=8000   # GridWorld
update_timestep=16000  # Others
```

### Option 2: Larger Networks
Edit agent creation in `advanced_train.py`:
```python
# From:
hidden_dim=512

# To:
hidden_dim=1024  # or even 2048
```

### Option 3: Parallel Training
Train all three environments simultaneously in separate terminals:

**Terminal 1:**
```python
from advanced_train import train_advanced_ppo
from advanced_gridworld_env import AdvancedGridWorldEnv

train_advanced_ppo(
    env_name="AdvancedGridWorld",
    env_creator=lambda: AdvancedGridWorldEnv(size=10, num_enemies=2, num_coins=5, max_steps=200),
    max_episodes=1000,
    max_timesteps=200,
    update_timestep=2000,
    save_interval=100,
    log_interval=20,
    use_cnn=False,
    hidden_dim=512
)
```

**Terminal 2:**
```bash
python -c "from advanced_train import train_advanced_ppo; train_advanced_ppo('LunarLander-v3', max_episodes=1000, ...)"
```

**Terminal 3:**
```bash
python -c "from advanced_train import train_advanced_ppo; train_advanced_ppo('Acrobot-v1', max_episodes=800, ...)"
```

This would use ~3-4GB VRAM total and cut training time to **~5-8 minutes**.

## Troubleshooting

### "CUDA out of memory"
- Reduce `hidden_dim` from 512 to 256
- Reduce `update_timestep`
- Close other GPU processes

### "CUDA not available" after reinstall
- Check NVIDIA drivers are installed: `nvidia-smi`
- Verify CUDA Toolkit 12.8 is installed
- Reinstall PyTorch from the official website

### Still slow after GPU enabled?
- Check GPU utilization: `nvidia-smi`
- Ensure no other processes are using GPU
- Verify model is on GPU:
  ```python
  import torch
  from advanced_ppo_agent import AdvancedPPOAgent
  agent = AdvancedPPOAgent(...)
  print(agent.device)  # Should show: cuda:0
  ```

## Current Files

✅ **GIF Animation**: `results/gridworld_gameplay.gif`
✅ **Key Frames**: `results/gridworld_gameplay_frames/*.png`
✅ **Trained Model**: `models/AdvancedGridWorld/best_model.pth`

You can view the GIF now while reinstalling PyTorch!
