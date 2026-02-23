import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import MNISTMetricDataset
from model import SimpleMetricEmbedding  # adjust if your filename differs

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    model = SimpleMetricEmbedding(input_channels=1, emb_size=32).to(device)
    model.train()

    # --------- 1) TRAIN split: expects (anchor, pos, neg, label) ----------
    train_ds = MNISTMetricDataset(split="train")
    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)

    anchor, pos, neg, y = next(iter(train_dl))
    anchor, pos, neg = anchor.to(device), pos.to(device), neg.to(device)

    # Forward + loss
    loss = model.loss(anchor, pos, neg)
    print("[train] anchor:", anchor.shape, "pos:", pos.shape, "neg:", neg.shape)
    print("[train] loss:", float(loss.item()), "shape:", loss.shape)

    # Backward sanity check
    loss.backward()
    grad_mean = model.block1[-1].weight.grad.abs().mean().item()
    print("[train] grad mean (block1 conv weight):", grad_mean)

    # Optional: compare with PyTorch TripletMarginLoss
    with torch.no_grad():
        a = model.get_features(anchor)
        p = model.get_features(pos)
        n = model.get_features(neg)

        torch_triplet = nn.TripletMarginLoss(margin=1.0, p=2, reduction="mean")
        ref_loss = torch_triplet(a, p, n)
        print("[train] ours vs torch:", float(loss.item()), "vs", float(ref_loss.item()))

    # --------- 2) EVAL split: expects (img, label) ----------
    model.eval()
    eval_ds = MNISTMetricDataset(split="traineval")  # or split="test"
    eval_dl = DataLoader(eval_ds, batch_size=64, shuffle=False, num_workers=0)

    img, label = next(iter(eval_dl))
    img = img.to(device)

    with torch.no_grad():
        feats = model.get_features(img)

    print("[eval] img:", img.shape, "label:", label.shape)
    print("[eval] feats:", feats.shape)  # (B, emb_size)
    print("[eval] feats mean/std:", feats.mean().item(), feats.std().item())

if __name__ == "__main__":
    main()
