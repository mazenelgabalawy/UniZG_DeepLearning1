import time
from pathlib import Path

import numpy as np
from torchvision.datasets import MNIST

import nn
import layers

DATA_DIR = Path(__file__).parent / 'datasets' / 'MNIST'
SAVE_DIR = Path(__file__).parent / 'out_train'

# Create Directory if it does not exist
SAVE_DIR.mkdir(parents=True, exist_ok=True)

config = {}
config['max_epochs'] = 8
config['batch_size'] = 50
config['save_dir'] = SAVE_DIR
config['lr_policy'] = {1:{'lr':1e-1}, 3:{'lr':1e-2}, 5:{'lr':1e-3}, 7:{'lr':1e-4}}

def dense_to_one_hot(y, class_count):
    return np.eye(class_count)[y]

np.random.seed(100) 
# np.random.seed(int(time.time() * 1e6) % 2**31)

ds_train, ds_test = MNIST(DATA_DIR, train=True, download=True), MNIST(DATA_DIR, train=False)
train_x = ds_train.data.reshape([-1, 1, 28, 28]).numpy().astype(np.float32) / 255
train_y = ds_train.targets.numpy()
train_x, valid_x = train_x[:55000], train_x[55000:]
train_y, valid_y = train_y[:55000], train_y[55000:]
test_x = ds_test.data.reshape([-1, 1, 28, 28]).numpy().astype(np.float32) / 255
test_y = ds_test.targets.numpy()
train_mean = train_x.mean()
train_x, valid_x, test_x = (x - train_mean for x in (train_x, valid_x, test_x))
train_y, valid_y, test_y = (dense_to_one_hot(y, 10) for y in (train_y, valid_y, test_y))


net = []
inputs = np.random.randn(config['batch_size'], 1, 28, 28) # Input size 28x28x1, Receptive field = 1
net += [layers.Convolution(inputs, 16, 5, "conv1")] # 16 filters of size 5x5 --> out: 24x24x16, Receptive field = 1 + (5-1)=5
net += [layers.MaxPooling(net[-1], "pool1")] # 2x2 max pooling with stride 2 --> out: 12x12x16, Rceptive field = 5 + (2-1)*1=6
net += [layers.ReLU(net[-1], "relu1")] # ReLU activation
net += [layers.Convolution(net[-1], 32, 5, "conv2")] # 32 filters of size 5x5 --> out: 8x8x32, Rceptive field = 6 + (5-1)*2=14
net += [layers.MaxPooling(net[-1], "pool2")] # 2x2 max pooling with stride 2 --> out: 4x4x32, Receptive field = 14 + (2-1)*2=16
net += [layers.ReLU(net[-1], "relu2")] # ReLU activation
# out = 7x7
net += [layers.Flatten(net[-1], "flatten3")] # Flatten --> out: 512
net += [layers.FC(net[-1], 512, "fc3")] # Fully connected layer to 512 units --> out: 512, Weight_shape: (512, 512)
net += [layers.ReLU(net[-1], "relu3")] # ReLU activation
net += [layers.FC(net[-1], 10, "logits")] # Fully connected layer to 10 units --> out: 10, Weight_shape: (10, 512)

loss = layers.SoftmaxCrossEntropyWithLogits()

nn.train(train_x, train_y, valid_x, valid_y, net, loss, config)
nn.evaluate("Test", test_x, test_y, net, loss, config)

# Using 32-bit floats (4 bytes) with a batch size of 50:
# FC_logits:  (50, 10)  -->  50 * 10 * 4 B  = 2 KB
# FC_fc3:     (50, 512) -->  50 * 512 * 4 B = 100 KB
# Conv2:      (50, 32, 4, 4) -->  50 * 32 * 4 * 4 * 4 B = 25 KB
# Conv1:      (50, 16, 12, 12) -->  50 * 16 * 12 * 12 * 4 B = 460 KB
# Total: 587 KB

# Final Results:
# Test accuracy = 99.10%
# Test Avg Loss = 0.0244
