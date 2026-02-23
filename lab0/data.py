import numpy as np
import random
from matplotlib import pyplot as plt

class Random2DGaussian:
    def __init__(self):
        self.minX, self.maxX = 0, 10
        self.minY, self.maxY = 0, 10
        self.mean = np.array([np.random.random_sample() * (self.maxX - self.minX) + self.minX,
                              np.random.random_sample() * (self.maxY - self.minY) + self.minY])
        eigenvalueX = (np.random.random_sample() * (self.maxX - self.minX) / 10)**2
        eigenvalueY = (np.random.random_sample() * (self.maxY - self.minY) / 10)**2
        D = np.array([[eigenvalueX, 0],
                        [0, eigenvalueY]])
        theta = np.random.random_sample() * 2 * np.pi
        R = np.array([[np.cos(theta),-np.sin(theta)],
                                  [np.sin(theta), np.cos(theta)]])

        self.cov = R.T @ D @ R

    def get_sample(self, num_samples=1):
        samples = np.random.multivariate_normal(self.mean,self.cov)
        for i in range(num_samples-1):
            samples = np.vstack([samples,np.random.multivariate_normal(self.mean, self.cov)])
        return samples


def sample_gauss_2d(C, N):
    '''
        Arguments
            C: number of Gaussian random distributions (should be 2 for binary)
            N: number of samples from each distribution
        Return values
            X: matrix of sampled distributions rows=sampled points, cols=distributions (C.N)x2
            Y: matrix of true classes (C.N)x1
    '''
    X = np.zeros((C * N, 2))
    Y = np.zeros((C * N, 1))
    
    for j in range(C):
        G = Random2DGaussian()
        start_idx = j * N
        end_idx = (j + 1) * N
        X[start_idx:end_idx] = G.get_sample(N)
        Y[start_idx:end_idx] = j

    return X, Y

def eval_perf_binary(Y,Y_):

    '''
        Arguments
            Y: array of probabilities P(Y=c1)
            Y_: array of true classes

        Return values
            accuracy: overall accuracy
            precision:
            recall: 
    '''

    # Threshold predictions at 0.5, True>0.5
    TP = np.sum((Y == 1) & (Y_ == 1))
    FP = np.sum((Y == 1) & (Y_ == 0))
    TN = np.sum((Y == 0) & (Y_ == 0))
    FN = np.sum((Y == 0) & (Y_ == 1))

    accuracy = (TP+TN)/(TP+TN+FP+FN)

    precision = TP/(TP+FP) if (TP+FP)>0 else 0

    recall = TP/(TP+FN) if (TP+FN)>0 else 0

    return accuracy, precision, recall

def eval_AP(Yr):
    """
    Calculate Average Precision (AP) from sorted true labels Yr (descending by predicted prob).
    """
    Yr = np.asarray(Yr).flatten()
    N = len(Yr)
    positives = np.sum(Yr)
    if positives == 0:
        return 0.0

    AP = 0.0
    for i in range(N):
        if Yr[i] == 1:
            TP = np.sum(Yr[i:])
            total_predicted_positives = N - i
            precision_at_i = TP / total_predicted_positives
            AP += precision_at_i

    AP /= positives
    return float(AP)


def graph_data(X, Y_, Y):
    '''
        X  ... data (np.array Nx2)
        Y_ ... true classes (np.array Nx1)
        Y  ... predicted classes (np.array Nx1)
    '''
    threshold = 0.5
    Y = (Y>=threshold).astype(int)
    Y_ = Y_.flatten()
    Y = Y.flatten()

    # Masks for correct and incorrect classifications
    correct_mask = (Y == Y_)
    incorrect_mask = (Y != Y_)

    # Colors based on ground-truth class
    correct_colors = np.where(Y_[correct_mask] == 0, 'grey', 'white')
    incorrect_colors = np.where(Y_[incorrect_mask] == 0, 'grey', 'white')

    # === Plot correctly classified points (circles) ===
    plt.scatter(
        X[correct_mask, 0],
        X[correct_mask, 1],
        facecolors=correct_colors,
        edgecolors='black',
        marker='o',    # circles
        s=50,
        label='Correct'
    )

    # === Plot incorrectly classified points (squares) ===
    plt.scatter(
        X[incorrect_mask, 0],
        X[incorrect_mask, 1],
        facecolors=incorrect_colors,
        edgecolors='black',
        marker='s',    # squares
        s=50,
        label='Incorrect'
    )

    plt.xlabel('x₁')
    plt.ylabel('x₂')
    plt.title('Binary Classification Results')
    plt.legend(loc='best')
    plt.axis('equal')

def graph_surface(fun, rect, offset=0.5, width=200, height=200):
    """
    Plot a scalar-valued function of 2D inputs.

    Args:
        fun    : callable taking an (N x 2) array and returning a (N,) or (N x 1) array
                 of scalar values (decision scores or probabilities).
        rect   : ([x_min, y_min], [x_max, y_max]) bounding box for visualization
        offset : scalar value for decision boundary (e.g. 0.5 for probabilities, 0 for SVM scores)
        width  : number of samples along x-axis (resolution)
        height : number of samples along y-axis (resolution)
    """
    # Unpack bounding box
    (xmin, ymin), (xmax, ymax) = rect[0], rect[1]

    # 1D coordinate ranges for grid
    xs = np.linspace(xmin, xmax, width)
    ys = np.linspace(ymin, ymax, height)

    # 2D coordinate plane
    XX, YY = np.meshgrid(xs, ys)  # shapes (height, width)

    # Make Nx2 array of points to pass into fun
    grid_points = np.stack([XX.ravel(), YY.ravel()], axis=1)  # (width*height, 2)

    # Evaluate decision function on all points
    Z = fun(grid_points)  # expect shape (N,) or (N,1)
    Z = np.asarray(Z).reshape(-1)  # flatten

    # Reshape back to grid for plotting (height, width)
    ZZ = Z.reshape((height, width))

    # Center the color map around offset:
    zmin, zmax = np.nanmin(ZZ), np.nanmax(ZZ)
    span = max(abs(zmax - offset), abs(offset - zmin))
    vmin = offset - span
    vmax = offset + span

    # Plot the function using pcolormesh. shading='auto' avoids edge mismatch warnings.
    plt.pcolormesh(XX, YY, ZZ, shading='auto', vmin=vmin, vmax=vmax)
    plt.colorbar(label='decision value')

    # Plot the decision border (contour on the offset level)
    try:
        cs = plt.contour(XX, YY, ZZ, levels=[offset], colors='k', linewidths=1.2)
    except Exception:
        # If contour fails (e.g. no crossing), just skip silently
        pass

    # Keep plot formatting consistent with graph_data
    plt.xlabel('x₁')
    plt.ylabel('x₂')
    plt.axis('equal')

    
def sigmoid(s:np.array):
    return (1/(1+np.exp(-s)))

# stable softmax
def stable_softmax(x):
    exp_x_shifted = np.exp(x - np.max(x))
    probs = exp_x_shifted / np.sum(exp_x_shifted)
    return probs

if __name__ == "__main__":
    np.random.seed(100)
    G = Random2DGaussian()
    samples = G.get_sample(200)
    plt.scatter(samples[:, 0], samples[:, 1])
    plt.show()
    # print(samples)
    # print(eval_AP([0,0,0,1,1,1]))  # → 1.0
    # print(eval_AP([0,0,1,0,1,1]))  # → 0.9166666666666666
    # print(eval_AP([0,1,0,1,0,1]))  # → 0.7555555555555555
    # print(eval_AP([1,0,1,0,1,0]))

