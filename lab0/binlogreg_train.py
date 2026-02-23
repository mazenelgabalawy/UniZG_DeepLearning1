from data import *
import numpy as np
import matplotlib.pyplot as plt

## HyperParameters
param_niter = 100
param_delta = 0.175
param_lambda = 0.1

loss_array = []


def binlogreg_train(X, Y_):
    '''
        Arguments:
            X: Data (NxD)
            Y_: True classes (Nx1)

        Returns:
            w, b: parameters for binary logistic regression
    
    '''
    N = X.shape[0]
    D = X.shape[1]

    w = np.random.randn(D).reshape(D,1) # w Dx1
    b = 0.0 # b 1x1

    for i in range(param_niter):
        # Classification Scores
        scores = np.dot(X,w) + b # Nx1

        # Posterior class probabilities c_1
        probs = sigmoid(scores)

        # Cross Entropy loss with regularization
        loss = -np.mean(Y_ * np.log(probs + 1e-8) + (1 - Y_) * np.log(1 - probs + 1e-8)) + param_lambda * np.sum(w**2)
        loss_array.append(loss)

        if i % 10 == 0:
            print(f"iteration {i}: loss {loss}")

        # derivative of the loss function with respect to classificaiton scores
        dL_dscores = probs - Y_

        # gradients with respect to parameters
        grad_w = (1/N) * np.dot(X.T, dL_dscores) + 2*param_lambda*w  # Dx1
        grad_b = (1/N) * np.sum(dL_dscores)  # scalar

        # modify parameters
        w -= param_delta * grad_w
        b -= param_delta * grad_b

    return w, b , loss_array

def binlogreg_classify(X, w:np.array, b:np.array):
    '''
        Arguments
            X: data, np.array (NxD)
            w, b: logistic regression parameters
    
        Return values
            probs: a posteriori probabilities for c1, dimensions Nx1
    '''

    return sigmoid(X @ w +b)

def binlogreg_decfun(w,b):
    def classify(X):
      return binlogreg_classify(X, w,b)
    return classify

if __name__=="__main__":
    np.random.seed()

    # get the training dataset
    X, Y_ = sample_gauss_2d(2, 200)

    # train the model
    w,b, loss_array = binlogreg_train(X, Y_)
    plt.plot(loss_array,label = 'Loss')
    plt.legend()
    plt.show()
    # evaluate the model on the training dataset
    probs = binlogreg_classify(X, w, b)
    Y_pred = (probs>=0.5).astype(int)
    # report performance
    accuracy, precision, recall = eval_perf_binary(Y_pred, Y_)
    AP = eval_AP(Y_[np.argsort(probs[:,0])])
    print(accuracy, precision, recall, AP)

    # graph the decision surface
    decfun = binlogreg_decfun(w,b)
    bbox=(np.min(X, axis=0), np.max(X, axis=0))
    graph_surface(decfun, bbox, offset=0.5)
    
    # graph the data points
    graph_data(X, Y_, Y_pred)

    # show the plot
    plt.show()

