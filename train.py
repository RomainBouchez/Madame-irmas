"""Entrainement du modele CNN avec validation et early stopping."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

from model import InstrumentCNN
from dataset import InstrumentTrainDataset, SpecAugment

# Hyperparametres
SPEC_DIR = "spectrograms"
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 5e-4
NUM_EPOCHS = 50
PATIENCE = 10


class AugmentedSubset:
    """Wrapper pour appliquer SpecAugment uniquement au subset d'entrainement."""

    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        spec, label = self.subset[idx]
        if self.transform is not None:
            spec = self.transform(spec)
        return spec, label


def main(logger=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Charger le dataset complet
    full_dataset = InstrumentTrainDataset(f"{SPEC_DIR}/train")
    print(f"Dataset total: {len(full_dataset)} spectrogrammes")

    # 2. Split stratifie 80/20 pour monitorer l'entrainement
    indices = list(range(len(full_dataset)))
    labels_list = [full_dataset[i][1] for i in indices]
    train_idx, val_idx = train_test_split(
        indices, test_size=0.20, stratify=labels_list, random_state=42
    )
    print(f"Train: {len(train_idx)} | Val: {len(val_idx)}")

    # 3. Subsets avec SpecAugment pour le train uniquement
    train_subset = Subset(full_dataset, train_idx)
    val_subset = Subset(full_dataset, val_idx)

    spec_augment = SpecAugment(freq_mask_param=12, time_mask_param=30, num_masks=3)
    train_dataset = AugmentedSubset(train_subset, transform=spec_augment)

    # 4. DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 5. Modele, loss, optimiseur, scheduler
    model = InstrumentCNN(num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parametres du modele: {total_params:,}")
    if logger:
        logger.log_model_info(total_params)

    # 6. Boucle d'entrainement
    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(NUM_EPOCHS):
        # --- Phase d'entrainement ---
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for specs, labels in train_loader:
            specs, labels = specs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(specs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * specs.size(0)
            train_correct += (outputs.argmax(1) == labels).sum().item()
            train_total += specs.size(0)

        # --- Phase de validation ---
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for specs, labels in val_loader:
                specs, labels = specs.to(device), labels.to(device)
                outputs = model(specs)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * specs.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += specs.size(0)

        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        avg_val_loss = val_loss / val_total

        scheduler.step(avg_val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch+1:02d}/{NUM_EPOCHS} | "
            f"Train Loss: {train_loss/train_total:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} Acc: {val_acc:.4f} | "
            f"LR: {current_lr:.6f}"
        )
        if logger:
            logger.log_epoch(
                epoch + 1,
                train_loss / train_total, train_acc,
                avg_val_loss, val_acc,
                current_lr,
            )

        # Early stopping + checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "best_model.pth")
            patience_counter = 0
            print(f"  -> Nouveau meilleur modele sauvegarde (val_acc={val_acc:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"  Early stopping a l'epoch {epoch+1}")
                if logger:
                    logger.log_training_end(best_val_acc, epoch + 1)
                break
    else:
        if logger:
            logger.log_training_end(best_val_acc, NUM_EPOCHS)

    print(f"\nMeilleure accuracy en validation: {best_val_acc:.4f}")
    print("Modele sauvegarde dans best_model.pth")


if __name__ == "__main__":
    main()
