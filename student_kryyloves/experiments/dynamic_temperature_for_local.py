"""
Dynamic Temperature эксперимент для SupCon Loss
Сравнивает фиксированную температуру с динамической (cosine annealing)
Локальная версия - запускается из папки student_kryyloves/
"""
import sys
from pathlib import Path

german_path = Path(__file__).resolve().parent.parent.parent / "student_Aniwarrior007"
sys.path.insert(0, str(german_path))

import math
import torch
from torch import nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# Импорт модулей Германа
from supcon.losses import SupConLoss
from supcon.models import Encoder, ProjectionHead, SupConModel, LinearClassifier
from supcon.data import build_loaders, build_transforms, TransformedSubset, stratified_split
from supcon.training import select_device, build_optimizer_scheduler
from supcon.evaluation import evaluate_classifier


class DynamicTemperatureSupCon(nn.Module):
    """
    Обертка над SupConLoss с динамической температурой
    Температура меняется по cosine annealing: τ_max → τ_min
    """
    def __init__(self, tau_max=0.5, tau_min=0.07, total_epochs=10):
        super().__init__()
        self.tau_max = tau_max
        self.tau_min = tau_min
        self.total_epochs = total_epochs
        self.current_epoch = 0
        self.base_loss = SupConLoss(temperature=tau_max, normalize=False)
    
    def get_current_tau(self):
        """Вычисляет текущую температуру по cosine annealing"""
        progress = self.current_epoch / max(1, self.total_epochs - 1)
        tau = self.tau_min + 0.5 * (self.tau_max - self.tau_min) * (1 + math.cos(math.pi * progress))
        return tau
    
    def update_temperature(self):
        """Обновляет температуру после каждой эпохи"""
        tau = self.get_current_tau()
        self.base_loss = SupConLoss(temperature=tau, normalize=False)
        self.current_epoch += 1
        return tau
    
    def forward(self, features, labels):
        """Вычисляет loss с текущей температурой"""
        return self.base_loss(features, labels)


def train_epoch_with_dynamic_tau(model, loader, criterion, optimizer, scheduler, device, epoch):
    """
    Одна эпоха обучения с динамической температурой
    Температура обновляется в начале каждой эпохи
    """
    model.train()
    total_loss = 0.0
    examples = 0
    
    current_tau = criterion.update_temperature()
    print(f"  Epoch {epoch}: τ = {current_tau:.4f}")
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        batch_size = labels.shape[0]
        
        optimizer.zero_grad(set_to_none=True)
        
        n_views = images.shape[1]
        projections = model(images.reshape(-1, 3, 32, 32)).reshape(batch_size, n_views, -1)
        
        loss = criterion(projections, labels)
        loss.backward()
        
        optimizer.step()
        scheduler.step()
        
        total_loss += float(loss.item()) * batch_size
        examples += batch_size
    
    return total_loss / examples, current_tau


def train_epoch_fixed_tau(model, loader, criterion, optimizer, scheduler, device):
    """
    Одна эпоха обучения с фиксированной температурой (baseline)
    """
    model.train()
    total_loss = 0.0
    examples = 0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        batch_size = labels.shape[0]
        
        optimizer.zero_grad(set_to_none=True)
        
        n_views = images.shape[1]
        projections = model(images.reshape(-1, 3, 32, 32)).reshape(batch_size, n_views, -1)
        
        loss = criterion(projections, labels)
        loss.backward()
        
        optimizer.step()
        scheduler.step()
        
        total_loss += float(loss.item()) * batch_size
        examples += batch_size
    
    return total_loss / examples


def run_dynamic_temperature_experiment(mode="smoke", epochs=5, device="cpu"):
    """
    Сравнение Dynamic Temperature с Fixed Temperature
    """
    print("Dynamic Temperature Experiment")
    
    tau_max = 0.5
    tau_min = 0.07
    tau_fixed = 0.1
    batch_size = 10 if mode == "smoke" else 128
    
    device = select_device(device)
    print(f"Device: {device}")
    
    if mode == "smoke":
        from supcon.experiment import SyntheticImages
        num_classes = 10
        train_size = 20
        val_size = 10
        
        train_dataset = SyntheticImages(train_size, num_classes, transform=build_transforms("contrastive", "cifar10"))
        val_dataset = SyntheticImages(val_size, num_classes, transform=build_transforms("eval", "cifar10"))
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    else:
        data_root = Path(__file__).resolve().parent.parent / "data"
        print(f"Data root: {data_root}")
        print(f"Data exists: {data_root.exists()}")
        
        batch_size = 32 if device.type == "cpu" else 128
        print(f"Using batch_size: {batch_size}")
        
        from supcon.data import build_loaders
        
        loaders_data = build_loaders(
            dataset="cifar10",
            data_dir=str(data_root),
            batch_size=batch_size,
            seed=42,
            num_workers=0,
            stage="contrastive",
            validation_fraction=0.1,
            download=False
        )
        
        train_loader = loaders_data.train
        val_loader = loaders_data.validation
        
        print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    
    torch.manual_seed(42)
    model_dynamic = SupConModel("resnet18").to(device)
    
    torch.manual_seed(42)
    model_fixed = SupConModel("resnet18").to(device)
    
    opt_dynamic = torch.optim.SGD(model_dynamic.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4)
    opt_fixed = torch.optim.SGD(model_fixed.parameters(), lr=0.05, momentum=0.9, weight_decay=1e-4)
    
    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch
    
    sched_dynamic = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dynamic, T_max=total_steps)
    sched_fixed = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fixed, T_max=total_steps)
    
    criterion_dynamic = DynamicTemperatureSupCon(tau_max=tau_max, tau_min=tau_min, total_epochs=epochs)
    criterion_fixed = SupConLoss(temperature=tau_fixed, normalize=False)
    
    history_dynamic = {"loss": [], "tau": []}
    history_fixed = {"loss": []}
    
    print(f"\nTraining for {epochs} epochs")
    print(f"Dynamic: τ from {tau_max} to {tau_min}")
    print(f"Fixed: τ = {tau_fixed}")
    print()
    
    for epoch in range(epochs):
        loss_dyn, tau = train_epoch_with_dynamic_tau(
            model_dynamic, train_loader, criterion_dynamic, opt_dynamic, sched_dynamic, device, epoch
        )
        history_dynamic["loss"].append(loss_dyn)
        history_dynamic["tau"].append(tau)
        
        loss_fix = train_epoch_fixed_tau(
            model_fixed, train_loader, criterion_fixed, opt_fixed, sched_fixed, device
        )
        history_fixed["loss"].append(loss_fix)
        
        print(f"  Loss - Dynamic: {loss_dyn:.4f}, Fixed: {loss_fix:.4f}\n")
    
    plot_results(history_dynamic, history_fixed, tau_max, tau_min, tau_fixed, mode)
    
    return history_dynamic, history_fixed


def plot_results(history_dynamic, history_fixed, tau_max, tau_min, tau_fixed, mode):
    """Строит графики сравнения"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = range(1, len(history_dynamic["loss"]) + 1)
    ax1.plot(epochs, history_dynamic["loss"], 'b-o', label='Dynamic τ', linewidth=2)
    ax1.plot(epochs, history_fixed["loss"], 'r-s', label=f'Fixed τ={tau_fixed}', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss: Dynamic и Fixed Temperature')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(epochs, history_dynamic["tau"], 'g-o', label='Dynamic τ', linewidth=2)
    ax2.axhline(y=tau_fixed, color='r', linestyle='--', label=f'Fixed τ={tau_fixed}')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Temperature (τ)')
    ax2.set_title('Temperature Schedule')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)
    save_path = results_dir / f"dynamic_tau_comparison_{mode}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nГрафики сохранены: {save_path}")
    plt.show()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Dynamic Temperature Experiment")
    parser.add_argument("--mode", type=str, default="smoke", choices=["smoke", "quick", "full"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--device", type=str, default="cpu")
    
    args = parser.parse_args()
    
    run_dynamic_temperature_experiment(mode=args.mode, epochs=args.epochs, device=args.device)
