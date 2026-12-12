import argparse
import json
import random
import time

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from pathlib import Path
from model import build_model

from dataset import FreshnessDataset, val_transform, get_dataloaders, CLASSES
from torch.utils.data import DataLoader

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_SAVE_DIR = BASE_DIR / "Resources" / "models"
MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True) 
MODEL_SAVE_PATH = MODEL_SAVE_DIR / "mobilenetv3_blood_cells.pth"

EPOCHS = 30 
LEARNING_RATE = 0.0001


def set_seed(seed: int):
    """Фиксирует зерно всех генераторов случайности: сплит, аугментации и
    инициализация весов становятся воспроизводимыми."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def train_model(seed: int, no_aug: bool = False):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Обучение запущено на: {device} (seed={seed}, "
          f"аугментации: {'выкл' if no_aug else 'вкл'})")

    # Абляция без аугментаций учится в отдельный файл, основные веса не трогаем
    model_path = MODEL_SAVE_DIR / ("mobilenetv3_blood_cells_noaug.pth" if no_aug
                                   else "mobilenetv3_blood_cells.pth")
    total_train_seconds = time.time()

    if no_aug:
        # Абляция: тот же пайплайн, но без аугментаций (только Resize+Normalize)
        train_dataset = FreshnessDataset(BASE_DIR / "Resources" / "img" / "train",
                                         transform=val_transform)
        val_dataset = FreshnessDataset(BASE_DIR / "Resources" / "img" / "val",
                                       transform=val_transform)
        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    else:
        train_loader, val_loader, train_dataset, val_dataset = get_dataloaders(batch_size=16)
    
    model = build_model(len(CLASSES)).to(device)
    
    criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_val_acc = 0.0
    best_val_loss = float("inf")

    print("Начинаем обучение...")
    for epoch in range(EPOCHS):


        model.train() 
        running_loss = 0.0
        correct_train = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(images)
            
            loss = criterion(outputs, labels)
            
            loss.backward()
            
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct_train += torch.sum(preds == labels.data)
            
        epoch_train_loss = running_loss / len(train_dataset)
        epoch_train_acc = correct_train.double() / len(train_dataset)

        #Фаза валидации
        model.eval() 
        val_loss = 0.0
        correct_val = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                correct_val += torch.sum(preds == labels.data)
                
        epoch_val_loss = val_loss / len(val_dataset)
        epoch_val_acc = correct_val.double().item() / len(val_dataset)

        print(f"Эпоха {epoch+1}/{EPOCHS} | "
              f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f}")


        if epoch_val_acc - best_val_acc >= -0.1 and epoch_val_loss <= best_val_loss:
            best_val_acc = epoch_val_acc
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), model_path)

    print(f"Обучение завершено. Итоговая модель лежит в {model_path}")

    # Мета-файл живёт рядом с весами: у каждой модели свои параметры обучения
    meta_path = model_path.with_suffix(".meta.json")
    meta_path.write_text(
        json.dumps({
            "seed": seed,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "no_aug": no_aug,
            "best_val_loss": round(best_val_loss, 4),
            "best_val_acc": round(best_val_acc, 4),
            "model_file": model_path.name,
            "train_seconds": round(time.time() - total_train_seconds, 2),
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Параметры обучения сохранены: {meta_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение классификатора клеток крови")
    parser.add_argument("--seed", type=int, default=7,
                        help="Зерно генератора случайности (воспроизводимость)")
    parser.add_argument("--no-aug", action="store_true",
                        help="Абляция: обучать без аугментаций")
    args = parser.parse_args()
    train_model(seed=args.seed, no_aug=args.no_aug)
