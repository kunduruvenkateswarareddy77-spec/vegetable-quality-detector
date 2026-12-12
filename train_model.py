import os
import random
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import warnings
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

DATASET_ROOT = r"c:\Users\Hp\Downloads\Fruits and Vegetable Quality Detector\Fruits_Vegetables_Dataset(12000)"
TRAIN_DIR = "training_data"
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_data():
    if os.path.exists(TRAIN_DIR):
        shutil.rmtree(TRAIN_DIR)

    os.makedirs(os.path.join(TRAIN_DIR, "Fresh"), exist_ok=True)
    os.makedirs(os.path.join(TRAIN_DIR, "Rotten"), exist_ok=True)

    print("Organizing dataset for training...")
    copied = 0
    for main_cat in ["Fruits", "Vegetables"]:
        main_path = os.path.join(DATASET_ROOT, main_cat)
        if not os.path.exists(main_path):
            continue

        for sub_cat in os.listdir(main_path):
            sub_path = os.path.join(main_path, sub_cat)
            if not os.path.isdir(sub_path):
                continue

            target_class = "Fresh" if sub_cat.startswith("Fresh") else "Rotten"
            files = [f for f in os.listdir(sub_path) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
            for file_name in files:
                src = os.path.join(sub_path, file_name)
                dst_name = f"{sub_cat}_{file_name}"
                dst = os.path.join(TRAIN_DIR, target_class, dst_name)
                shutil.copy(src, dst)
                copied += 1
    print(f"Data preparation complete. Copied {copied} images.")


def run_epoch(model, loader, criterion, device, optimizer=None):
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()

    running_loss = 0.0
    total = 0
    correct = 0
    preds_all = []
    labels_all = []

    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        if train_mode:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train_mode):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if train_mode:
                loss.backward()
                optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        preds_all.extend(predicted.cpu().numpy())
        labels_all.extend(labels.cpu().numpy())

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = 100.0 * correct / max(total, 1)
    return epoch_loss, epoch_acc, np.array(labels_all), np.array(preds_all)


def train():
    set_seed()
    warnings.filterwarnings("ignore", message="Palette images with Transparency expressed in bytes")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomResizedCrop(192, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.08),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((192, 192)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    full_train_aug_dataset = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    full_eval_dataset = datasets.ImageFolder(TRAIN_DIR, transform=val_transform)

    indices = np.arange(len(full_eval_dataset))
    labels = np.array([full_eval_dataset.samples[i][1] for i in indices])
    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.2,
        stratify=labels,
        random_state=SEED,
    )

    train_loader = DataLoader(
        Subset(full_train_aug_dataset, train_indices.tolist()),
        batch_size=64,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        Subset(full_eval_dataset, val_indices.tolist()),
        batch_size=64,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_ftrs, 2)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier[3].parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(model.classifier[3].parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    phase1_epochs = 4
    phase2_epochs = 6
    patience = 4
    patience_counter = 0
    best_val_acc = 0.0
    best_epoch = 0

    print("Starting phase 1 (train classifier head)...")
    for epoch in range(1, phase1_epochs + 1):
        start_time = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc, _, _ = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step(val_acc)
        elapsed = time.time() - start_time
        print(f"[P1 Epoch {epoch}/{phase1_epochs}] {elapsed:.1f}s")
        print(f"  Train Loss: {tr_loss:.4f}, Train Acc: {tr_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f}, Val Acc:   {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(model.state_dict(), "food_model_best.pth")
            print(f"  New best model saved (Val Acc: {val_acc:.2f}%)")
            patience_counter = 0
        else:
            patience_counter += 1

    print("Starting phase 2 (fine-tune final feature blocks + head)...")
    for param in model.features[-2:].parameters():
        param.requires_grad = True

    optimizer = optim.AdamW(
        [
            {"params": model.features[-2:].parameters(), "lr": 2e-4},
            {"params": model.classifier[3].parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    for epoch in range(1, phase2_epochs + 1):
        start_time = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc, val_labels, val_preds = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step(val_acc)
        elapsed = time.time() - start_time
        print(f"[P2 Epoch {epoch}/{phase2_epochs}] {elapsed:.1f}s")
        print(f"  Train Loss: {tr_loss:.4f}, Train Acc: {tr_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f}, Val Acc:   {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = phase1_epochs + epoch
            torch.save(model.state_dict(), "food_model_best.pth")
            print(f"  New best model saved (Val Acc: {val_acc:.2f}%)")
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at phase-2 epoch {epoch}.")
            break

    model.load_state_dict(torch.load("food_model_best.pth", map_location=device))
    torch.save(model.state_dict(), "food_model.pth")
    print(f"Training complete! Best validation accuracy: {best_val_acc:.2f}% (epoch {best_epoch})")
    print("Model saved as food_model.pth")
    model_size_mb = os.path.getsize("food_model.pth") / (1024 * 1024)
    print(f"Model size: {model_size_mb:.2f} MB")

    with open("classes.txt", "w", encoding="utf-8") as class_file:
        for cls in full_eval_dataset.classes:
            class_file.write(f"{cls}\n")

    _, _, final_labels, final_preds = run_epoch(model, val_loader, criterion, device, optimizer=None)
    final_acc = accuracy_score(final_labels, final_preds)
    print("\n=== Final Model Evaluation ===")
    print(f"Final Validation Accuracy: {final_acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(final_labels, final_preds, target_names=full_eval_dataset.classes))
    print("\nConfusion Matrix:")
    print(confusion_matrix(final_labels, final_preds))


if __name__ == "__main__":
    prepare_data()
    train()
