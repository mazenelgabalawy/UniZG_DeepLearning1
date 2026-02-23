import time
from pathlib import Path

import numpy as np
from torchvision.datasets import MNIST

import nn
import layers

import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).parent / 'datasets' / 'MNIST'
SAVE_DIR = Path(__file__).parent / 'ouput' / 'out_l2reg_1e-1'

# Create Directory if it does not exist
SAVE_DIR.mkdir(parents=True, exist_ok=True)

config = {}
config['max_epochs'] = 8
config['batch_size'] = 50
config['save_dir'] = SAVE_DIR
config['weight_decay'] = 1e-1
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

weight_decay = config['weight_decay']
net = []
regularizers = []
inputs = np.random.randn(config['batch_size'], 1, 28, 28)
net += [layers.Convolution(inputs, 16, 5, "conv1")]
regularizers += [layers.L2Regularizer(net[-1].weights, weight_decay, 'conv1_l2reg')]
net += [layers.MaxPooling(net[-1], "pool1")]
net += [layers.ReLU(net[-1], "relu1")]
net += [layers.Convolution(net[-1], 32, 5, "conv2")]
regularizers += [layers.L2Regularizer(net[-1].weights, weight_decay, 'conv2_l2reg')]
net += [layers.MaxPooling(net[-1], "pool2")]
net += [layers.ReLU(net[-1], "relu2")]
## 7x7
net += [layers.Flatten(net[-1], "flatten3")]
net += [layers.FC(net[-1], 512, "fc3")]
regularizers += [layers.L2Regularizer(net[-1].weights, weight_decay, 'fc3_l2reg')]
net += [layers.ReLU(net[-1], "relu3")]
net += [layers.FC(net[-1], 10, "logits")]

data_loss = layers.SoftmaxCrossEntropyWithLogits()
loss = layers.RegularizedLoss(data_loss, regularizers)

# nn.train(train_x, train_y, valid_x, valid_y, net, loss, config)
# nn.evaluate("Test", test_x, test_y, net, loss, config)



# Results for different regularization (Random Seed = 100 used in all experiments for consistency):
# Without regularization (from train.py):
# Accuracy = 99.10% Avg Loss = 0.0244

# weight_decay = 1e-3:
# Accuracy: 99.11% Avg loss: 0.3121

# weight_decay = 1e-2:
# Accuracy: 98.67% Avg loss: 0.1647

# weight_decay = 1e-1:
# Accuracy: 96.61% Avg loss: 0.4035


# Without regularization, the model achieves high accuracy (99.10%) and low very low average loss (0.0244),
# indicating good fit to the training data but may be slightly overfitting. Using L2 regularization with weight decay of 1e-3 maintains
# similar accuracy (99.11%) but increases average loss (0.3121) due to the penalty on large weights, helping to reduce overfitting.
# and improving generalization. Further increasing weight decay to 1e-2 decreases accuracy to 98.67% and average loss to 0.1647,
# showing a trade-off between generalization and fitting the training data. A high weight decay of 1e-1 significantly reduces accuracy to 96.61%
# and increases average loss to 0.4035, indicating underfitting as the model is overly constrained by the regularization, 
# preventing it from capturing the underlying data patterns effectively.

# Plot 4 filters from the first convolutional layer:
no_regularization_img_path = Path(__file__).parent / 'output' /'out_train' / 'conv1_epoch_08_step_045000_input_000.png'
weight_decay_1e_3_img_path = Path(__file__).parent / 'output' /'out_l2reg_1e-3' / 'conv1_epoch_08_step_050000_input_000.png'
weight_decay_1e_2_img_path = Path(__file__).parent / 'output' /'out_l2reg_1e-2' / 'conv1_epoch_08_step_050000_input_000.png'
weight_decay_1e_1_img_path = Path(__file__).parent / 'output' /'out_l2reg_1e-1' / 'conv1_epoch_08_step_050000_input_000.png'
fig, axes = plt.subplots(2,2, figsize=(12,7))
axes[0,0].imshow(plt.imread(no_regularization_img_path))
axes[0,0].set_title('Without regularization')
axes[0,1].imshow(plt.imread(weight_decay_1e_3_img_path))
axes[0,1].set_title('With weight decay = 1e-3')
axes[1,0].imshow(plt.imread(weight_decay_1e_2_img_path))
axes[1,0].set_title('With weight decay = 1e-2')
axes[1,1].imshow(plt.imread(weight_decay_1e_1_img_path))
axes[1,1].set_title('With weight decay = 1e-1')
plt.tight_layout()
plt.show()

# Comparing Filters from the first convolutional layer for different weight decay values:
# The filters learned without regularization appear more sharp and distinct, capturing clear edge and texture patterns from the input images.
# However, these sharp edges may also indicate model fitting to noise in the training data, leading to potential overfitting.

# With a small weight decay of 1e-3, the filters remain relatively sharp but start to show slight blurring, indicating some regularization effect,
# while maintaining the ability to learn useful features.

# Increasing weight decay to 1e-2 results in noticeably blurrier filters, suggesting that the model is being constrained more heavily, while still 
# capturing some useful features, where edges are still clear while the surroundings are blurred out. 

# At a high weight decay of 1e-1, the filters become very smooth and lack distinct patterns, indicating that 
# the model is underfitting and unable to learn meaningful features from the data due to excessive regularization. Overall, as weight decay increases,
# the learned filters transition from sharp and detailed to overly smooth and uninformative.
