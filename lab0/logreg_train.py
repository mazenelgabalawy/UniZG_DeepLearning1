from data import *
import numpy as np
import matplotlib.pyplot as plt

## HyperParameters
param_niter = 100
param_delta = 0.175
param_lambda = 0.1

def logreg_train(X, Y_):
    '''
        Arguments:
            X: Data matrix (N x D)
            Y_: True classes, one-hot encoded (N x C)

        Returns:
            W, b: trained parameters for multiclass logistic regression
    '''

    N, D = X.shape
    C = Y_.shape[1]

    # initialize parameters
    W = np.random.randn(D, C) * 0.01   # (D x C)
    b = np.zeros((1, C))               # (1 x C)

    for i in range(param_niter):
        # 1️⃣  Forward pass
        scores = np.dot(X, W) + b          # (N x C)

        # 2️⃣  Softmax probabilities
        probs = stable_softmax(scores)     # (N x C)

        # 3️⃣  Cross-entropy loss with L2 regularization
        loss = -np.sum(Y_ * np.log(probs + 1e-8)) / N + param_lambda * np.sum(W ** 2)

        if i % 100 == 0:
            print(f"iteration {i}: loss {loss:.6f}")

        # 4️⃣  Backprop / gradient computation
        dL_ds = (probs - Y_) / N           # (N x C)
        grad_W = np.dot(X.T, dL_ds) + 2 * param_lambda * W   # (D x C)
        grad_b = np.sum(dL_ds, axis=0, keepdims=True)        # (1 x C)

        # 5️⃣  Parameter update (gradient descent)
        W -= param_delta * grad_W
        b -= param_delta * grad_b

    return W,b


if __name__ == "__main__":
    X,Y_ = sample_gauss_2d(3,200)

    W,b = logreg_train(X,Y_)
    print(W)
    print(b)
