import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os
import csv
import time

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.counter = 0

    def step(self, metric):
        if self.best is None or metric < self.best - self.min_delta:
            self.best = metric
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience

def save_checkpoint(state, filename):
    torch.save(state, filename)

def load_checkpoint(path, model, optimizer=None, scheduler=None, device='cpu'):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    if optimizer is not None and 'optim_state' in ckpt:
        optimizer.load_state_dict(ckpt['optim_state'])
    if scheduler is not None and 'sched_state' in ckpt and ckpt['sched_state'] is not None:
        try:
            scheduler.load_state_dict(ckpt['sched_state'])
        except Exception:
            pass
    return ckpt.get('epoch', None), ckpt.get('best_metric', None)


def train_epoch(model, dataloader, optimizer, scheduler=None, clip_grad_norm=1.0, device='cuda'):
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        images = batch['image'].to(device)
        tgt = batch['tokens'].to(device)
        inputs = tgt[:, :-1]
        targets = tgt[:, 1:]
        tgt_mask = model.decoder.generate_square_subsequent_mask(inputs.size(1), device)
        logits = model(images, tgt_tokens=inputs, tgt_mask=tgt_mask)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=0)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
        optimizer.step()
        total_loss += loss.item() * images.size(0)
    avg = total_loss / len(dataloader.dataset)
    if scheduler is not None and isinstance(scheduler, ReduceLROnPlateau):
        scheduler.step(avg)
    return avg


def validate(model, dataloader, device='cuda'):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            tgt = batch['tokens'].to(device)
            inputs = tgt[:, :-1]
            targets = tgt[:, 1:]
            tgt_mask = model.decoder.generate_square_subsequent_mask(inputs.size(1), device)
            logits = model(images, tgt_tokens=inputs, tgt_mask=tgt_mask)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=0)
            total_loss += loss.item() * images.size(0)
    avg = total_loss / len(dataloader.dataset)
    return avg


def train_loop(model, train_loader, val_loader, optimizer, scheduler=None, num_epochs=50, device='cuda', out_dir='checkpoints', earlystop=None):
    os.makedirs(out_dir, exist_ok=True)
    best_val = float('inf')
    history = []
    for epoch in range(1, num_epochs+1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler=scheduler, device=device)
        val_loss = validate(model, val_loader, device=device)
        elapsed = time.time() - t0
        print(f"Epoch {epoch}: train {train_loss:.4f} val {val_loss:.4f} time {elapsed:.1f}s")
        if scheduler is not None and not isinstance(scheduler, ReduceLROnPlateau):
            try:
                scheduler.step()
            except Exception:
                pass
        ckpt_path = os.path.join(out_dir, f'checkpoint_epoch{epoch}.pt')
        save_checkpoint({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optim_state': optimizer.state_dict(),
            'sched_state': getattr(scheduler, 'state_dict', lambda: None)(),
            'best_metric': best_val
        }, ckpt_path)
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optim_state': optimizer.state_dict(),
                'sched_state': getattr(scheduler, 'state_dict', lambda: None)(),
                'best_metric': best_val
            }, os.path.join(out_dir, 'best.pt'))
        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_loss': val_loss})
        with open(os.path.join(out_dir, 'history.csv'), 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['epoch','train_loss','val_loss'])
            writer.writeheader()
            writer.writerows(history)
        if earlystop and earlystop.step(val_loss):
            print("Early stopping triggered.")
            break
    return history
