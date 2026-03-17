"""Main training loop for genome diffusion model."""

import math
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..diffusion.noise_schedule import NoiseSchedule
from ..diffusion.forward_process import ForwardProcess
from ..diffusion.loss import diffusion_loss, masked_accuracy
from .ema import EMA


class Trainer:
    """Training loop for genome diffusion."""

    def __init__(
        self,
        model: nn.Module,
        train_dataset,
        config: dict,
        device: torch.device = None,
    ):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)

        # Diffusion components
        diff_cfg = config["diffusion"]
        self.schedule = NoiseSchedule(
            timesteps=diff_cfg["timesteps"],
            schedule=diff_cfg["schedule"],
            s=diff_cfg.get("schedule_s", 0.008),
        ).to(self.device)
        self.forward_process = ForwardProcess(self.schedule)

        # Data
        data_cfg = config["data"]
        self.dataloader = DataLoader(
            train_dataset,
            batch_size=data_cfg["batch_size"],
            shuffle=True,
            num_workers=data_cfg.get("num_workers", 4),
            pin_memory=True,
            drop_last=True,
        )

        # Optimizer
        train_cfg = config["training"]
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_cfg["lr"],
            weight_decay=train_cfg["weight_decay"],
        )
        self.max_steps = train_cfg["max_steps"]
        self.warmup_steps = train_cfg["warmup_steps"]
        self.grad_clip = train_cfg["grad_clip"]

        # EMA
        self.ema = EMA(model, decay=train_cfg.get("ema_decay", 0.9999))

        # Mixed precision
        self.scaler = torch.amp.GradScaler("cuda") if train_cfg.get("mixed_precision") and self.device.type == "cuda" else None
        self.amp_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16

        # Logging
        self.log_every = train_cfg.get("log_every", 100)
        self.save_every = train_cfg.get("save_every", 5000)

        self.global_step = 0

    def _lr_schedule(self, step: int) -> float:
        """Warmup + cosine decay learning rate schedule."""
        if step < self.warmup_steps:
            return step / max(1, self.warmup_steps)
        progress = (step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def _update_lr(self):
        factor = self._lr_schedule(self.global_step)
        for pg in self.optimizer.param_groups:
            pg["lr"] = self.config["training"]["lr"] * factor

    def train(self, save_dir: str = "checkpoints"):
        """Run the training loop."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        self.model.train()
        data_iter = iter(self.dataloader)
        T = self.schedule.timesteps
        start_time = time.time()
        running_loss = 0.0
        running_acc = 0.0

        while self.global_step < self.max_steps:
            # Get batch (cycle through data)
            try:
                x_0 = next(data_iter)
            except StopIteration:
                data_iter = iter(self.dataloader)
                x_0 = next(data_iter)

            x_0 = x_0.to(self.device)
            B = x_0.shape[0]

            # Sample random timesteps
            t = torch.randint(1, T + 1, (B,), device=self.device)

            # Forward diffusion: add noise
            x_t, mask = self.forward_process.q_sample(x_0, t)

            # Model prediction
            self._update_lr()
            self.optimizer.zero_grad()

            if self.scaler is not None:
                with torch.amp.autocast("cuda", dtype=self.amp_dtype):
                    logits = self.model(x_t, t)
                    loss = diffusion_loss(logits, x_0, mask)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(x_t, t)
                loss = diffusion_loss(logits, x_0, mask)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            # EMA update
            self.ema.update(self.model)

            # Logging
            running_loss += loss.item()
            with torch.no_grad():
                running_acc += masked_accuracy(logits, x_0, mask)

            self.global_step += 1

            if self.global_step % self.log_every == 0:
                avg_loss = running_loss / self.log_every
                avg_acc = running_acc / self.log_every
                elapsed = time.time() - start_time
                steps_per_sec = self.global_step / elapsed
                lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"step {self.global_step:>6d} | "
                    f"loss {avg_loss:.4f} | "
                    f"acc {avg_acc:.3f} | "
                    f"lr {lr:.2e} | "
                    f"{steps_per_sec:.1f} steps/s"
                )
                running_loss = 0.0
                running_acc = 0.0

            if self.global_step % self.save_every == 0:
                self._save_checkpoint(save_path)

        self._save_checkpoint(save_path)
        print(f"Training complete. {self.global_step} steps.")

    def _save_checkpoint(self, save_path: Path):
        ckpt = {
            "step": self.global_step,
            "model": self.model.state_dict(),
            "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.config,
        }
        path = save_path / f"checkpoint_{self.global_step}.pt"
        torch.save(ckpt, path)
        print(f"Saved checkpoint: {path}")
