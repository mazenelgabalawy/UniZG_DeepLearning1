import os
import math
import numpy as np
import matplotlib.pyplot as plt
import pickle
import skimage as ski
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


'''
    This module contains utility functions for:
    - preparing convolutional weights for visualization
    - drawing convolutional filters
    - shuffling data
    - unpickling files
    - plotting training progress
    - visualizing top misclassified images
'''


def train(x_train, y_train, x_valid, y_valid, model, loss, device, config, save_conv_layers=True):
    lr_policy = config['lr_policy']
    batch_size = config['batch_size']
    max_epochs = config['max_epochs']
    l2_lambda = config.get('l2_lambda', config.get('weight_decay', 0.0))
    save_dir = config['save_dir']
    num_workers = int(config.get('num_workers', 2))

    # tracking for plots
    plot_data = {'train_loss': [], 'valid_loss': [], 'train_acc': [], 'valid_acc': [], 'lr': []}

    model = model.to(device)
    y_train = y_train.long()
    y_valid = y_valid.long()

    first_epoch = min(lr_policy.keys())
    optimizer = torch.optim.SGD(model.parameters(), lr=lr_policy[first_epoch]['lr'], weight_decay=l2_lambda)
    print(f"Epoch {first_epoch}: Set learning rate to {lr_policy[first_epoch]['lr']} (L2={l2_lambda})")

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0))
    valid_loader = DataLoader(TensorDataset(x_valid, y_valid), batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers > 0))

    for epoch in range(1, max_epochs + 1):
        if epoch in lr_policy:
            lr = lr_policy[epoch]['lr']
            for g in optimizer.param_groups:
                g['lr'] = lr

        # TRAIN epoch
        model.train()
        correct_so_far = 0
        processed_so_far = 0
        ce_sum = 0.0  # sum of CE over samples

        for _, (batch_x_cpu, batch_y_cpu) in enumerate(train_loader):
            batch_x = batch_x_cpu.to(device, non_blocking=True)
            batch_y = batch_y_cpu.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            ce_loss = loss(logits, batch_y)
            ce_loss.backward()
            optimizer.step()

            bs = batch_x.size(0)
            ce_sum += ce_loss.item() * bs
            preds = logits.argmax(dim=1)
            correct_so_far += (preds == batch_y).sum().item()
            processed_so_far += bs


        # finalize train metrics for epoch
        train_ce_avg = ce_sum / max(1, processed_so_far)
        train_acc_epoch = 100.0 * correct_so_far / max(1, processed_so_far)
        train_reported_loss = train_ce_avg + (0.5 * l2_lambda * _l2_penalty(model)).item()

        # VALID epoch
        model.eval()
        with torch.no_grad():
            ce_sum_v, total_v, correct_v = 0.0, 0, 0
            for batch_x_cpu, batch_y_cpu in valid_loader:
                batch_x = batch_x_cpu.to(device, non_blocking=True)
                batch_y = batch_y_cpu.to(device, non_blocking=True)
                logits = model(batch_x)
                ce = loss(logits, batch_y)
                bs = batch_x.size(0)
                ce_sum_v += ce.item() * bs
                total_v += bs
                correct_v += (logits.argmax(1) == batch_y).sum().item()

            valid_ce_avg = ce_sum_v / max(1, total_v)
            valid_acc_epoch = 100.0 * correct_v / max(1, total_v)
            valid_reported_loss = valid_ce_avg + (0.5 * l2_lambda * _l2_penalty(model)).item()

        # log and print
        current_lr = optimizer.param_groups[0]['lr']
        plot_data['train_loss'].append(train_reported_loss)
        plot_data['valid_loss'].append(valid_reported_loss)
        plot_data['train_acc'].append(train_acc_epoch)
        plot_data['valid_acc'].append(valid_acc_epoch)
        plot_data['lr'].append(current_lr)

        print(f"epoch {epoch} — Train Loss = {train_reported_loss:.6f}, Train Acc = {train_acc_epoch:.2f}% | "
              f"Valid Loss = {valid_reported_loss:.6f}, Valid Acc = {valid_acc_epoch:.2f}% | LR = {current_lr}")
        
        # save conv filters
        if save_conv_layers:
            w1_uint8 = prepare_weights_for_visualization(model, conv_layer_name='conv1')
            w2_uint8 = prepare_weights_for_visualization(model, conv_layer_name='conv2')
            draw_conv_filters('conv1',epoch, processed_so_far, w1_uint8, save_dir)
            draw_conv_filters('conv2',epoch, processed_so_far, w2_uint8, save_dir)

    # create and save plot, return the figure for further use
    fig = plot_training_progress(save_dir, plot_data)
    return fig
        
def evaluate(name, x, y, net, loss, config):
    """
    Evaluate a dataset without training:
    - Compute confusion matrix
    - Overall accuracy
    - Per-class precision and recall
    - Average CE loss over samples

    Args:
        name: label for the dataset (e.g., 'Train', 'Valid', 'Test')
        x: tensor [N, C, H, W], float32 (CPU)
        y: tensor [N], long (CPU)
        net: model
        loss: nn.CrossEntropyLoss
        config: dict, may include batch_size, device, num_workers, lr
    """
    device = config.get('device', torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    batch_size = int(config.get('batch_size', 128))
    num_workers = int(config.get('num_workers', 2))

    loader = DataLoader(
        TensorDataset(torch.as_tensor(x, dtype=torch.float32),
                      torch.as_tensor(y, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0)
    )

    net.eval()
    num_classes = int(config.get('num_classes', 10))

    # Accumulators
    ce_sum = 0.0
    total = 0

    # Create confusion matrix on the same device as the model/batches
    device = config.get('device', torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    M = torch.zeros((num_classes, num_classes), dtype=torch.long, device=device)

    with torch.no_grad():
        for bx_cpu, by_cpu in loader:
            bx = bx_cpu.to(device, non_blocking=True)
            by = by_cpu.to(device, non_blocking=True)

            logits = net(bx)
            ce = loss(logits, by)
            bs = bx.size(0)
            ce_sum += ce.item() * bs
            total += bs

            preds = logits.argmax(dim=1)
            # Update confusion matrix (all tensors on the same device)
            idx = by * num_classes + preds
            M.view(-1).index_add_(0, idx, torch.ones_like(idx, dtype=torch.long, device=device))

    # Move to CPU for further computations/printing
    M_cpu = M.cpu()

    # Metrics from confusion matrix
    tp = M_cpu.diag().to(torch.float32)
    per_class_total_true = M_cpu.sum(dim=1).to(torch.float32)   # row sum
    per_class_total_pred = M_cpu.sum(dim=0).to(torch.float32)   # col sum

    # Avoid division by zero
    precision = torch.where(per_class_total_pred > 0, tp / per_class_total_pred, torch.zeros_like(tp))
    recall    = torch.where(per_class_total_true > 0, tp / per_class_total_true, torch.zeros_like(tp))

    accuracy = (tp.sum() / max(1, total)).item() * 100.0
    avg_loss = ce_sum / max(1, total)

    # Report
    print(f"\n[{name}] Avg Loss = {avg_loss:.6f}, Accuracy = {accuracy:.2f}%")
    lr = config.get('lr', None)
    if lr is not None:
        print(f"[{name}] Learning rate = {lr}")
    print(f"[{name}] Confusion Matrix:")
    print(M_cpu.numpy())
    for c in range(num_classes):
        print(f"[{name}] Class {c}: Recall = {recall[c].item():.4f}, Precision = {precision[c].item():.4f}")

    # Return metrics if caller wants to plot over epochs
    return {
        'avg_loss': avg_loss,
        'accuracy': accuracy,
        'confusion': M_cpu,
        'precision': precision.cpu(),
        'recall': recall.cpu(),
        'lr': lr
    }


def _l2_penalty(model):
    return sum(p.pow(2).sum() for p in model.parameters())


def draw_image(img, mean, std):
    # img: [C,H,W] normalized float
    img = img.transpose(1, 2, 0)
    img = (img * std) + mean
    img = np.clip(img, 0, 255).astype(np.uint8)
    ski.io.imshow(img)
    ski.io.show()



def prepare_weights_for_visualization(model, conv_layer_name='conv1'):
    # Get weights from the specified conv layer
    w = getattr(model, conv_layer_name).weight.detach().cpu().numpy().astype(np.float32)

    # Normalize per-filter over all channels
    w_min = w.min(axis=(1,2,3), keepdims=True)
    w_max = w.max(axis=(1,2,3), keepdims=True)
    w = (w - w_min) / (w_max - w_min + 1e-8)

    return w  # shape: [F, 3, K, K]

def draw_conv_filters(conv_layer_name, epoch, step, weights, save_dir):
    w = weights.copy()
    num_filters = w.shape[0]
    num_channels = w.shape[1]
    k = w.shape[2]

    assert w.shape[3] == w.shape[2]

    # Convert to HWC for plotting
    w = w.transpose(2, 3, 1, 0)

    # Normalize safely
    w -= w.min()
    w /= (w.max() + 1e-8)

    border = 1
    cols = 8
    rows = math.ceil(num_filters / cols)

    width = cols * k + (cols - 1) * border
    height = rows * k + (rows - 1) * border

    # Force uint8 image
    img = np.zeros([height, width, num_channels], dtype=np.uint8)

    for i in range(num_filters):
        r = (i // cols) * (k + border)
        c = (i % cols) * (k + border)
        
        filt = (w[:, :, :, i] * 255).astype(np.uint8)
        img[r:r+k, c:c+k, :] = filt

    filename = f'{conv_layer_name}_epoch_{epoch:02d}_step_{step:06d}.png'
    os.makedirs(save_dir, exist_ok=True)
    
    # Repeat channels if needed for gray images
    if num_channels == 1:
        img = img.repeat(3, axis=2)
    
    ski.io.imsave(os.path.join(save_dir, filename), img)

def shuffle_data(data_x, data_y):
    indices = np.arange(data_x.shape[0])
    np.random.shuffle(indices)
    shuffled_data_x = np.ascontiguousarray(data_x[indices])
    shuffled_data_y = np.ascontiguousarray(data_y[indices])
    return shuffled_data_x, shuffled_data_y

def unpickle(file):
    fo = open(file, 'rb')
    dict = pickle.load(fo, encoding='latin1')
    fo.close()
    return dict

def plot_training_progress(save_dir, data):
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16,8))

    linewidth = 2
    legend_size = 10
    train_color = 'm'
    val_color = 'c'

    num_points = len(data['train_loss'])
    x_data = np.linspace(1, num_points, num_points)
    ax1.set_title('Cross-entropy loss')
    ax1.plot(x_data, data['train_loss'], marker='o', color=train_color,
             linewidth=linewidth, linestyle='-', label='train')
    ax1.plot(x_data, data['valid_loss'], marker='o', color=val_color,
             linewidth=linewidth, linestyle='-', label='validation')
    ax1.legend(loc='upper right', fontsize=legend_size)
    ax2.set_title('Average class accuracy')
    ax2.plot(x_data, data['train_acc'], marker='o', color=train_color,
             linewidth=linewidth, linestyle='-', label='train')
    ax2.plot(x_data, data['valid_acc'], marker='o', color=val_color,
             linewidth=linewidth, linestyle='-', label='validation')
    ax2.legend(loc='upper left', fontsize=legend_size)
    ax3.set_title('Learning rate')
    ax3.plot(x_data, data['lr'], marker='o', color=train_color,
             linewidth=linewidth, linestyle='-', label='learning_rate')
    ax3.legend(loc='upper left', fontsize=legend_size)

    save_path = os.path.join(save_dir, 'training_plot.png')
    print('Plotting in: ', save_path)
    fig.savefig(save_path)
    return fig

def visualize_top_misclassified_grid(model, x, y, mean, std, device, top_k=20, batch_size=256, class_names=None):
    """
    Visualize top-k misclassified images with largest per-sample loss in a single figure.
    Creates a 4x5 grid (32x32 images fit well). Prints correct and top-3 predicted classes in titles.
    """
    model.eval()
    x_t = torch.as_tensor(x, dtype=torch.float32)
    y_t = torch.as_tensor(y, dtype=torch.long)

    loader = DataLoader(TensorDataset(x_t, y_t), batch_size=batch_size, shuffle=False, pin_memory=True)
    losses, probs_all, indices = [], [], []

    with torch.no_grad():
        offset = 0
        for bx_cpu, by_cpu in loader:
            bx = bx_cpu.to(device, non_blocking=True)
            by = by_cpu.to(device, non_blocking=True)
            logits = model(bx)
            per_sample_ce = F.cross_entropy(logits, by, reduction='none')  # [B]
            probs = logits.softmax(dim=1)  # [B,10]
            losses.append(per_sample_ce.cpu())
            probs_all.append(probs.cpu())
            indices.append(torch.arange(offset, offset + bx.size(0)))
            offset += bx.size(0)

    losses = torch.cat(losses)           # [N]
    probs_all = torch.cat(probs_all)     # [N,10]
    indices = torch.cat(indices)         # [N]

    pred_idx = probs_all.argmax(dim=1)
    mis_mask = (pred_idx != y_t)
    if mis_mask.sum().item() == 0:
        print("No misclassified samples.")
        return None

    mis_losses = losses[mis_mask]
    mis_probs = probs_all[mis_mask]
    mis_indices = indices[mis_mask]
    mis_true = y_t[mis_mask]

    k = min(top_k, mis_losses.numel())
    top_vals, top_pos = torch.topk(mis_losses, k=k, largest=True)
    sel_idx = mis_indices[top_pos].tolist()
    sel_true = mis_true[top_pos].tolist()
    sel_probs = mis_probs[top_pos].numpy()  # [k,10]

    # Prepare a single figure (4x5 grid)
    rows, cols = 4, 5
    fig, axes = plt.subplots(rows, cols, figsize=(12, 10))
    axes = axes.flatten()

    def cname(c):
        return class_names[c] if class_names and 0 <= c < len(class_names) else str(c)

    for i in range(k):
        idx = sel_idx[i]
        true_cls = sel_true[i]
        probs = sel_probs[i]
        top3 = probs.argsort()[-3:][::-1]
        # denormalize image for plotting
        img = np.array(x)[idx]            # [C,H,W] normalized
        img = img.transpose(1, 2, 0)      # [H,W,C]
        img = (img * std) + mean
        img = np.clip(img, 0, 255).astype(np.uint8)

        ax = axes[i]
        ax.imshow(img)
        ax.axis('off')
        title = f"T:{cname(true_cls)} | P:{cname(top3[0])},{cname(top3[1])},{cname(top3[2])}\nLoss:{top_vals[i].item():.3f}"
        ax.set_title(title, fontsize=8)

    # Hide any unused axes if k < rows*cols
    for j in range(k, rows * cols):
        axes[j].axis('off')

    fig.tight_layout()
    return fig
