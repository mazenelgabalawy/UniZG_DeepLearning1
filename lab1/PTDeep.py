import data
import torch
from torch import nn
import numpy as np
from functools import partial
import matplotlib.pyplot as plt
import copy

class PTDeep(torch.nn.Module):
    def __init__(self, configuration, activation_fn=torch.relu, use_batch_norm=False):
        """
        Arguments:
         - configuration: list of integers specifying the number of units in each layer
        """
        super().__init__()
        self.activation_fn = activation_fn
        self.use_batch_norm = use_batch_norm

        # Initialize weights and biases using ParameterList
        
        # Weights are randomly initialized with small values
        self.weights = nn.ParameterList([
            nn.Parameter(torch.randn(configuration[i], configuration[i + 1]) * 0.01)
            for i in range(len(configuration) - 1)
        ])
        # Biases are initialized to zeros
        self.biases = nn.ParameterList([
            nn.Parameter(torch.zeros(configuration[i + 1]))
            for i in range(len(configuration) - 1)
        ])
        
        # Batch normalization layers
        if use_batch_norm:
            self.bn_layers = nn.ModuleList([
                nn.BatchNorm1d(configuration[i + 1])
                for i in range(len(configuration) - 1)
            ])

            
        
    def forward(self, x):
        for i in range(len(self.weights)):
            # affine
            x = x @ self.weights[i] + self.biases[i]

            # apply batch norm (for all layers except final one)
            if self.use_batch_norm and i < len(self.weights) - 1:
                x = self.bn_layers[i](x)

            # activation
            if i < len(self.weights) - 1:
                x = self.activation_fn(x)
        return x

    def get_loss(self, X, Yoh_, param_lambda):
        """
        Compute the loss with L2 regularization.
        """
        N = X.shape[0]
        outputs = self.forward(X)
        probs = torch.softmax(outputs, dim=1)
        loss = -torch.mean(torch.sum(Yoh_ * torch.log(probs + 1e-9), dim=1))

        # L2 regularization
        l2_reg = sum(torch.sum(w**2) for w in self.weights)
        loss += 0.5 * param_lambda * l2_reg

        return loss

    def count_params(self):
        """
        Prints parameters name and shape and returns total number of parameters.
        Includes BatchNorm learnable parameters (gamma/weight and beta/bias) when enabled.
        """
        total = 0
        for i, (w, b, bn) in enumerate(
            zip(self.weights,
                self.biases,
                self.bn_layers if self.use_batch_norm else [None]*len(self.weights))
        ):
            total += w.numel() + b.numel()

            # batch norm learnable params (2 per BN: weight(gamma) and bias(beta))
            if bn is not None:
                bn_params = sum(p.numel() for p in bn.parameters())  # weight + bias
                print(f"Layer {i}: Weights Shape: {w.shape}, Biases Shape: {b.shape}, BatchNorm Params: {bn_params} (weight + bias)")
                total += bn_params
            else:
                print(f"Layer {i}: Weights Shape: {w.shape}, Biases Shape: {b.shape}")

        print(f"Total parameters: {total}")
        return total
    
# Full-batch training and mini-batch training functions

def train(model, X_train, Y_train, X_val=None, Y_val=None, param_niter=1e3,
          param_delta=0.01, param_lambda=1e-4, threshold=1e-4,
          optimizer_class=torch.optim.SGD, device=None):
    """
    Full-batch training with iteration-based updates.
    Tracks loss per iteration and optionally uses a validation set for early stopping.
    
    Returns:
        losses: list of training losses per iteration
        best_model: model state_dict with lowest validation loss (or last if no val)
    """
    if device is None:
        device = next(model.parameters()).device

    model.train()
    X_train = X_train.to(device)
    Y_train = Y_train.to(device)
    if X_val is not None:
        X_val = X_val.to(device)
        Y_val = Y_val.to(device)

    optimizer = optimizer_class(model.parameters(), lr=param_delta)

    losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_state = copy.deepcopy(model.state_dict())

    print_rate = max(1, param_niter // 10)

    for i in range(int(param_niter)):
        optimizer.zero_grad()
        loss = model.get_loss(X_train, Y_train, param_lambda)
        loss_val = loss.item()
        losses.append(loss_val)

        if loss_val < threshold:
            print(f"Early stopping at iteration {i}: Loss = {loss_val:.6e}")
            break

        loss.backward()
        optimizer.step()

        # validation check
        if X_val is not None:
            model.eval()
            val_loss = model.get_loss(X_val, Y_val, param_lambda).item()
            val_losses.append(val_loss)
            model.train()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())

        if i % print_rate == 0:
            msg = f"Iteration {i}/{param_niter}: Train Loss = {loss_val:.6e}"
            if X_val is not None:
                msg += f", Val Loss = {val_losses[-1]:.6e}"
            print(msg)

    print("Training completed.")
    if X_val is not None:
        model.load_state_dict(best_model_state)

    return losses, val_losses

            
def train_mb(model, X_train, Y_train, X_val=None, Y_val=None,
             epochs=50, param_delta=0.01, param_lambda=1e-4, batch_size=64,
             threshold=1e-4, optimizer_class=torch.optim.SGD, device=None,
             lr_scheduler=None, gamma=0.0, early_stopping_patience = 1e4, use_batch_norm=False):
    """
    Mini-batch training with epoch-based updates.
    Shuffles dataset each epoch and supports validation-based early stopping.
    Supports optional learning rate scheduler (called after each epoch).
    
    Returns:
        epoch_losses: list of training epoch-average losses
        val_losses: list of validation epoch-average losses
        best_model: model state_dict with lowest validation loss
    """
    if device is None:
        device = next(model.parameters()).device

    model.train()
    X_train = X_train.to(device)
    Y_train = Y_train.to(device)
    if X_val is not None:
        X_val = X_val.to(device)
        Y_val = Y_val.to(device)

    optimizer = optimizer_class(model.parameters(), lr=param_delta)
    if lr_scheduler is not None:
        scheduler = lr_scheduler(optimizer, gamma=gamma)
    else:
        scheduler = None

    epoch_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_model_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    
    N = X_train.shape[0]
    print_rate = max(1, epochs // 10)

    for epoch in range(epochs):
        perm = torch.randperm(N, device=X_train.device)
        X_shuffled = X_train[perm]
        Y_shuffled = Y_train[perm]

        epoch_loss = 0.0
        num_batches = 0        

        for i in range(0, N, batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            Y_batch = Y_shuffled[i:i+batch_size]

            optimizer.zero_grad()
            loss = model.get_loss(X_batch, Y_batch, param_lambda)
            loss_val = loss.item()
            loss.backward()
            optimizer.step()

            epoch_loss += loss_val
            num_batches += 1
        
        # average epoch loss
        epoch_loss /= max(1, num_batches)
        epoch_losses.append(epoch_loss)

        # validation
        if X_val is not None:
            model.eval()
            val_loss = model.get_loss(X_val, Y_val, param_lambda).item()
            val_losses.append(val_loss)
            model.train()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1

        # early stopping
        if epoch_loss < threshold:
            print(f"Early stopping at epoch {epoch+1}: Train Loss = {epoch_loss:.6e}")
            break
        if no_improve >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch+1}: No improvement for {early_stopping_patience} epochs")
            break

        # step learning rate scheduler if exists
        if scheduler is not None:
            scheduler.step()

        # print
        if epoch % print_rate == 0 or epoch == epochs - 1:
            msg = f"Epoch {epoch+1}/{epochs}: Train Loss = {epoch_loss:.6e}"
            if X_val is not None:
                msg += f", Val Loss = {val_losses[-1]:.6e}"
            print(msg)

    print("Training completed.")
    model.load_state_dict(best_model_state)

    return epoch_losses, val_losses

def eval(model, X):
    """
    Arguments:
       - model: type: PTDeep
       - X: actual datapoints [NxD], type: torch.Tensor
       Returns: predicted class probabilities [NxC], type: np.array
    """

    if isinstance(X, np.ndarray):
        X_torch = torch.tensor(X, dtype=torch.float32)
    else:
        X_torch = X.float()

    # Ensure the input tensor is on the same device as the model
    X_torch = X_torch.to(next(model.parameters()).device)

    with torch.no_grad():
        outputs = model.forward(X_torch)
        probs = torch.softmax(outputs, dim=1)

    return probs.cpu().numpy()  # Move to CPU before converting to NumPy
