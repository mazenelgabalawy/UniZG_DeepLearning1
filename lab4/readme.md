# Lab 4 – Metric Embeddings with Triplet Loss

This project implements **metric learning** on the MNIST dataset using a CNN trained with
**triplet loss**. Instead of predicting class labels directly, the model learns an embedding
space where similar digits are close and different digits are far apart.

## Files
- `dataset.py`  
  MNIST dataset adapted for metric learning.  
  Returns `(anchor, positive, negative)` triplets during training and supports removing a class
  from the training set for open-set evaluation.

- `model.py`  
  Contains:
  - `SimpleMetricEmbedding`: CNN producing embedding vectors and triplet loss.
  - `IdentityModel`: baseline using raw image vectors without learning.

- `utils.py`  
  Training and evaluation utilities:
  - training loop
  - computation of class mean representations
  - nearest-prototype classification
  - saving/loading model parameters

- `task3.ipynb`  
  Training and evaluation of the metric embedding model and IdentityModel.
  Reports classification accuracy on validation/test sets.

- `task4.ipynb`  
  PCA-based visualization of MNIST in:
  - image space
  - learned embedding space  
  Includes comparison between models trained with all digits and with one digit removed.

## How to run
Install dependencies:
```bash
pip install torch torchvision numpy matplotlib jupyter
