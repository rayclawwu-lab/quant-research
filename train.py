import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import time
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from prepare_liquidity import LOOKBACK_WINDOW, NUM_FEATURES, TIME_BUDGET, make_dataloader, evaluate_strategy

# ---------------------------------------------------------------------------
# Quant Model Architecture (TCN for Microstructure)
# ---------------------------------------------------------------------------

@dataclass
class QuantConfig:
    num_features: int = 8
    hidden_dim: int = 64
    n_layers: int = 3
    dropout: float = 0.2

class QuantModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        self.conv1 = nn.Conv1d(config.num_features, config.hidden_dim, kernel_size=3, padding=1, dilation=1)
        self.conv2 = nn.Conv1d(config.hidden_dim, config.hidden_dim, kernel_size=3, padding=2, dilation=2)
        self.conv3 = nn.Conv1d(config.hidden_dim, config.hidden_dim, kernel_size=3, padding=4, dilation=4)
        
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(config.dropout)
        
        self.fc1 = nn.Linear(config.hidden_dim, config.hidden_dim // 2)
        self.action_head = nn.Linear(config.hidden_dim // 2, 1)

    def forward(self, features, targets=None):
        x = features.transpose(1, 2)
        
        x = self.activation(self.conv1(x))
        x = self.activation(self.conv2(x))
        x = self.activation(self.conv3(x))
        
        x = x.transpose(1, 2)
        last_step = x[:, -1, :].contiguous() 
        
        out = self.activation(self.fc1(last_step))
        action_logits = self.action_head(out)
        action = torch.tanh(action_logits)
        
        if targets is not None:
            transaction_cost = 0.00005
            pnl = (action * targets) - transaction_cost * torch.abs(action)
            
            # 使用 F.relu 提取虧損部分，避免 bool 轉 float 在這台 ARM CPU 上造成 backward SIGILL
            downside_pnl = F.relu(-pnl)
            
            # Penalize downside heavily
            penalized_pnl = pnl - 1.5 * downside_pnl
            
            # 使用 softsign 壓縮極端值，避免單筆極端行情主導梯度
            squashed_pnl = F.softsign(penalized_pnl * 1000.0) / 1000.0
            
            loss = -squashed_pnl.mean()
            return loss
            
        return action

    def setup_optimizer(self, lr=1e-3, weight_decay=1e-2):
        return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    LR = 1e-3
    DEVICE_BATCH_SIZE = 128
    HIDDEN = 64
    LAYERS = 3
    WD = 0.05
    WARMUP_STEPS = 10

    torch.manual_seed(1337)
    device = torch.device("cpu")

    config = QuantConfig(
        num_features=NUM_FEATURES,
        hidden_dim=HIDDEN,
        n_layers=LAYERS,
        dropout=0.2
    )

    print("Initializing model...")
    model = QuantModel(config)
    model.to(device)

    print("Initializing optimizer...")
    optimizer = model.setup_optimizer(lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    
    print("Initializing dataloader...")
    train_loader = make_dataloader(DEVICE_BATCH_SIZE, LOOKBACK_WINDOW, "train", device)

    total_training_time = 0
    step = 0
    smooth_train_loss = 0

    print("Starting training...")
    while True:
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        
        if step < WARMUP_STEPS:
            curr_lr = LR * (step + 1) / WARMUP_STEPS
            for param_group in optimizer.param_groups:
                param_group['lr'] = curr_lr
        
        try:
            x, y, epoch = next(train_loader)
        except Exception as e:
            print(f"Error fetching data: {e}")
            break
            
        try:
            loss = model(x, y)
        except Exception as e:
            print(f"Error in forward pass: {e}")
            break
            
        try:
            loss.backward()
        except Exception as e:
            print(f"Error in backward pass: {e}")
            break
            
        try:
            optimizer.step()
        except Exception as e:
            print(f"Error in optimizer step: {e}")
            break
        
        if step >= WARMUP_STEPS:
            scheduler.step()
        
        dt = time.time() - t0
        total_training_time += dt
        
        train_loss_f = loss.item()
        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1))
        
        pct_done = 100 * min(total_training_time / TIME_BUDGET, 1.0)
        if step % 10 == 0:
            print(f"step {step:05d} ({pct_done:.1f}%) | Loss: {debiased_smooth_loss:.6f} | dt: {dt*1000:.0f}ms | LR: {optimizer.param_groups[0]['lr']:.6f}", flush=True)

        if total_training_time >= TIME_BUDGET:
            break
        step += 1

    print("\nEvaluating Quant Strategy...")
    val_score = evaluate_strategy(model, DEVICE_BATCH_SIZE, device)

    print(f"---")
    print(f"val_bpb: {val_score:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")