import os
import argparse
from torch.utils.data import DataLoader
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from dataset import FacesDataset
from model import SmallGridNet

def train_epoch(model, loader, optimizer, device, criterion):
    model.train()
    total_loss = 0.0
    for imgs, targets in tqdm(loader, desc='train', leave=False):
        imgs = imgs.to(device)
        targets = targets.to(device)  # B x 1 x 13 x 13
        optimizer.zero_grad()
        logits = model(imgs)  # B x 1 x 13 x 13
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)

def valid_epoch(model, loader, device, criterion):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for imgs, targets in tqdm(loader, desc='val', leave=False):
            imgs = imgs.to(device)
            targets = targets.to(device)
            logits = model(imgs)
            loss = criterion(logits, targets)
            total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device:", device)
    train_ds = FacesDataset(root=args.root, split='train', img_size=args.img_size)
    val_ds = FacesDataset(root=args.root, split='val', img_size=args.img_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = SmallGridNet()
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss()  # логиты -> sigmoid внутри
    optimizer = Adam(model.parameters(), lr=args.lr)

    best_val = float('inf')
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, device, criterion)
        val_loss = valid_epoch(model, val_loader, device, criterion)
        print(f"Epoch {epoch}/{args.epochs} — train_loss: {train_loss:.4f}  val_loss: {val_loss:.4f}")
        # сохранить
        ckpt_path = os.path.join(args.checkpoint_dir, f'model_epoch{epoch}.pth')
        torch.save({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'val_loss': val_loss
        }, ckpt_path)
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, 'best_model.pth'))
            print("Saved best model.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, default='faces_dataset')
    parser.add_argument('--img_size', type=int, default=416)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    args = parser.parse_args()
    main(args)
