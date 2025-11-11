import numpy as np
from read_cifar import *
import matplotlib.pyplot as plt
def distance_matrix(X, Y):
    """ Compute the distance matrix between two datasets X and Y.
    """
    import numpy as np

    # Ensure inputs are numpy arrays
    X = np.asarray(X)
    Y = np.asarray(Y)

    # Compute the squared norms of each row in X and Y
    X_norms = np.sum(X ** 2, axis=1).reshape(-1, 1)
    Y_norms = np.sum(Y ** 2, axis=1).reshape(1, -1)

    # Compute the distance matrix using the formula: ||x - y||^2 = ||x||^2 + ||y||^2 - 2<x, y>
    D = X_norms + Y_norms - 2 * np.dot(X, Y.T)

    # Return the square root of the distances to get the Euclidean distance
    return np.sqrt(D)

def knn_predict(dists,labels_train,k):
    """Predict the labels for the test data based on the distance matrix and training labels.

    Args:
        dists: A numpy array of shape (num_test, num_train) representing distances between test and training points.
        labels_train: A numpy array of shape (num_train,) representing the labels of the training data.
        k: An integer representing the number of nearest neighbors to consider.
    Returns:
        A numpy array of shape (num_test,) representing the predicted labels for the test data.
    """
    num_test = dists.shape[0]
    y_pred = np.zeros(num_test, dtype=labels_train.dtype)
    for i in range(num_test):
        nearest_neighbors = np.argsort(dists[i])[:k]
        nearest_labels = labels_train[nearest_neighbors]
        y_pred[i] = np.bincount(nearest_labels).argmax()
    return y_pred
def evaluate_knn(data_train, labels_train, data_test, labels_test, k):
    """Evaluate the k-NN classifier on the test dataset.

    Args:
        data_train: A numpy array of shape (num_train, data_size) representing the training data.
        labels_train: A numpy array of shape (num_train,) representing the labels of the training data.
        data_test: A numpy array of shape (num_test, data_size) representing the test data.
        labels_test: A numpy array of shape (num_test,) representing the labels of the test data.
        k: An integer representing the number of nearest neighbors to consider.
    Returns:
        A float representing the accuracy of the k-NN classifier on the test dataset.
    """
    dists = distance_matrix(data_test, data_train)
    y_pred = knn_predict(dists, labels_train, k)
    accuracy = np.mean(y_pred == labels_test)
    return accuracy
#For split_factor=0.9, 
# plot the variation of the accuracy as a function of k (from 1 to 20). Save the plot as an image named knn.png in the directory results.

def plot_knn_accuracy(data,labels, split_factor=0.9):
    ks = range(1, 21)
    accuracies = []
    (data_train, labels_train), (data_test, labels_test) = split_dataset(data, labels, split=split_factor)  
    for k in ks:
        accuracy = evaluate_knn(data_train, labels_train, data_test, labels_test, k)
        accuracies.append(accuracy)
        print(f'k={k}, Accuracy={accuracy:.4f}')
    plt.figure()
    plt.plot(ks, accuracies, marker='o')
    plt.title('k-NN Classifier Accuracy vs k')
    plt.xlabel('Number of Nearest Neighbors (k)')
    plt.ylabel('Accuracy')
    plt.xticks(ks)
    plt.grid()
    plt.savefig('results/knn.png')
    plt.show()

