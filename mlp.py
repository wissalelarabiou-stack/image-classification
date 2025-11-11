import numpy as np
import matplotlib.pyplot as plt
from read_cifar import *
import os
def learn_once_mse(w1,b1,w2,b2,data,targets,lr=0.01):
    """
    Perform one step of gradient descent on the MLP with MSE loss.
    Returns updated weights and biases.
    """
    N = data.shape[0]

    # Forward pass
    a0 = data
    z1 = np.matmul(a0, w1) + b1
    a1 = 1 / (1 + np.exp(-z1))
    z2 = np.matmul(a1, w2) + b2
    a2 = 1 / (1 + np.exp(-z2))
    predictions = a2

    # Compute loss (MSE)
    loss = np.mean(np.square(predictions - targets))

    # Backward pass
    dC_da2 = (2 / N) * (predictions - targets)
    da2_dz2 = a2 * (1 - a2)
    dz2_dw2 = a1
    #dz2_db2 = 1
    dz2_da1 = w2

    dC_dz2 = dC_da2 * da2_dz2
    dC_dw2 = np.matmul(dz2_dw2.T, dC_dz2)
    dC_db2 = np.sum(dC_dz2, axis=0, keepdims=True)
    dC_da1 = np.matmul(dC_dz2, dz2_da1.T)

    da1_dz1 = a1 * (1 - a1)
    dz1_dw1 = a0
    dz1_db1 = 1

    dC_dz1 = dC_da1 * da1_dz1
    dC_dw1 = np.matmul(dz1_dw1.T, dC_dz1)
    dC_db1 = np.sum(dC_dz1, axis=0, keepdims=True)

    # Update weights and biases
    w2 -= lr * dC_dw2
    b2 -= lr * dC_db2
    w1 -= lr * dC_dw1
    b1 -= lr * dC_db1

    return w1, b1, w2, b2, loss

def one_hot(labels, num_classes=None):
    """Converts a (n)-D array to the corresponding (n+1)-D one-hot matrix"""
    if num_classes is None:
        num_classes = np.max(labels) + 1
    one_hot_matrix = np.zeros((labels.shape[0], num_classes))
    one_hot_matrix[np.arange(labels.shape[0]), labels] = 1
    return one_hot_matrix

def softmax(z):
    """Calcule le softmax de manière numériquement stable."""
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def learn_once_cross_entropy(w1,b1,w2,b2,data,labels_train,lr=0.01):
    """
    Perform one step of gradient descent on the MLP with cross-entropy loss.
    Returns updated weights and biases.
    """
    N = data.shape[0]

    # Forward pass
    a0 = data
    z1 = np.matmul(a0, w1) + b1
    a1 = 1 / (1 + np.exp(-z1))
    z2 = np.matmul(a1, w2) + b2
    a2 = softmax(z2) 
    predictions = a2

    # Compute loss (Cross-Entropy)
    loss = -np.mean(np.sum(labels_train * np.log(predictions + 1e-15), axis=1))

    # Backward pass
    dC_dz2 = (predictions - labels_train) / N 
    dz2_dw2 = a1
    dz2_da1 = w2

    dC_dw2 = np.matmul(dz2_dw2.T, dC_dz2)
    dC_db2 = np.sum(dC_dz2, axis=0, keepdims=True)
    dC_da1 = np.matmul(dC_dz2, dz2_da1.T)

    da1_dz1 = a1 * (1 - a1)
    dz1_dw1 = a0

    dC_dz1 = dC_da1 * da1_dz1
    dC_dw1 = np.matmul(dz1_dw1.T, dC_dz1)
    dC_db1 = np.sum(dC_dz1, axis=0, keepdims=True)

    # Update weights and biases
    w2 -= lr * dC_dw2
    b2 -= lr * dC_db2
    w1 -= lr * dC_dw1
    b1 -= lr * dC_db1

    return w1, b1, w2, b2, loss
def learn_once_entropy_sgd(w1,b1,w2,b2,data,labels_train,lr=0.01):
    N = 1
    i=np.random.randint(0, data.shape[0])

    data=data[i:i+1]

    # Forward pass
    a0 = data
    z1 = np.matmul(a0, w1) + b1
    a1 = 1 / (1 + np.exp(-z1))
    z2 = np.matmul(a1, w2) + b2
    a2 = softmax(z2) 
    predictions = a2

    # Compute loss (Cross-Entropy)
    loss = -np.mean(np.sum(labels_train * np.log(predictions + 1e-15), axis=1))

    # Backward pass
    dC_dz2 = (predictions - labels_train) / N 
    dz2_dw2 = a1
    dz2_da1 = w2

    dC_dw2 = np.matmul(dz2_dw2.T, dC_dz2)
    dC_db2 = np.sum(dC_dz2, axis=0, keepdims=True)
    dC_da1 = np.matmul(dC_dz2, dz2_da1.T)

    da1_dz1 = a1 * (1 - a1)
    dz1_dw1 = a0

    dC_dz1 = dC_da1 * da1_dz1
    dC_dw1 = np.matmul(dz1_dw1.T, dC_dz1)
    dC_db1 = np.sum(dC_dz1, axis=0, keepdims=True)

    # Update weights and biases
    w2 -= lr * dC_dw2
    b2 -= lr * dC_db2
    w1 -= lr * dC_dw1
    b1 -= lr * dC_db1

    return w1, b1, w2, b2, loss 
def train_mlp(w1, b1, w2, b2, data, labels, num_epoch=100, lr=0.01):
    """
    Entraîne le MLP pour un nombre donné d'époques.
    """
    train_accuracies = []
    one_hot_labels = one_hot(labels) # Convertir en one-hot pour l'entraînement
    
    for epoch in range(num_epoch):
        # Utiliser les labels one-hot pour la descente de gradient
        w1, b1, w2, b2, loss = learn_once_cross_entropy(w1, b1, w2, b2, data, one_hot_labels, lr)
        
        # Calcul de la précision (pour le monitoring)
        a0 = data
        z1 = np.matmul(a0, w1) + b1
        a1 = 1 / (1 + np.exp(-z1))
        z2 = np.matmul(a1, w2) + b2
        a2 = softmax(z2) 
        predictions_indices = np.argmax(a2, axis=1)
        
        # Comparer avec les labels originaux (non one-hot)
        accuracy = np.mean(predictions_indices == labels) 
        train_accuracies.append(accuracy)
        
    return w1, b1, w2, b2, train_accuracies
def test_mlp(w1,b1,w2,b2,data_test,labels_test):
    """
    Test the MLP on the test dataset.
    Returns the test accuracy as a float.
    """
    a0 = data_test
    z1 = np.matmul(a0, w1) + b1
    a1 = 1 / (1 + np.exp(-z1))
    z2 = np.matmul(a1, w2) + b2
    a2 = softmax(z2)
    predictions = np.argmax(a2, axis=1)
    test_accuracy = np.mean(predictions == labels_test)
    return test_accuracy
def run_mlp_training(data_train, labels_train, data_test, labels_test, d_h=64,
                     num_epoch=100, lr=0.01):
    """
    Initialize and train the MLP, then test it.
    Returns train_accuracies the list of train accuracies across epochs as a list of floats,
    and test_accuracy the test accuracy as a float.
    """
    # Initialize weights and biases
    d_in=data_train.shape[1]
    d_out=10
    w1 = np.random.randn(d_in, d_h) * 0.01
    b1 = np.zeros((1, d_h))
    w2 = np.random.randn(d_h, d_out) * 0.01
    b2 = np.zeros((1, d_out))

    # Train the MLP
    w1, b1, w2, b2, train_accuracies = train_mlp(w1, b1, w2, b2, data_train, labels_train, num_epoch, lr)

    # Test the MLP
    test_accuracy = test_mlp(w1, b1, w2, b2, data_test, labels_test)

    return train_accuracies, test_accuracy

def plot_mlp_accuracy(data_train,labels_train,data_test, labels_test
                      ,d_h=64, learning_rate=0.1, num_epoch=100, title='mlp'):
    train_accuracies, test_accuracy = run_mlp_training(data_train, labels_train,data_test, labels_test,d_h,
                                                     num_epoch, learning_rate)    
    print(f"\nFinal Test Accuracy: {test_accuracy:.4f}")

    plt.figure()
    plt.plot(range(1, num_epoch + 1), train_accuracies, label='Training Accuracy')
    plt.xlabel('Epochs')        
    plt.ylabel('Accuracy')
    plt.title('MLP Training Accuracy over Epochs')
    plt.legend()
    plt.grid()
    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, f'{title}.png')
    plt.savefig(file_path)
    plt.show()
#on cree les memes fonctions mais au lieu de la fct d'activation sigmoid on utilise la fonction relu
def relu(z):
    """Applies the ReLU activation function."""
    return np.maximum(0, z)
def relu_derivative(z):
    """Computes the derivative of the ReLU function."""
    return (z > 0).astype(float)
def learn_once_cross_entropy_relu(w1,b1,w2,b2,data,labels_train,lr=0.01):
    """
    Perform one step of gradient descent on the MLP with cross-entropy loss using ReLU activation.
    Returns updated weights and biases.
    """
    N = data.shape[0]

    # Forward pass
    a0 = data
    z1 = np.matmul(a0, w1) + b1
    a1 = relu(z1)
    z2 = np.matmul(a1, w2) + b2
    a2 = softmax(z2) 
    predictions = a2

    # Compute loss (Cross-Entropy)
    loss = -np.mean(np.sum(labels_train * np.log(predictions + 1e-15), axis=1))

    # Backward pass
    dC_dz2 = (predictions - labels_train) / N 
    dz2_dw2 = a1
    dz2_da1 = w2

    dC_dw2 = np.matmul(dz2_dw2.T, dC_dz2)
    dC_db2 = np.sum(dC_dz2, axis=0, keepdims=True)
    dC_da1 = np.matmul(dC_dz2, dz2_da1.T)

    da1_dz1 = relu_derivative(z1)
    dz1_dw1 = a0

    dC_dz1 = dC_da1 * da1_dz1
    dC_dw1 = np.matmul(dz1_dw1.T, dC_dz1)
    dC_db1 = np.sum(dC_dz1, axis=0, keepdims=True)

    # Update weights and biases
    w2 -= lr * dC_dw2
    b2 -= lr * dC_db2
    w1 -= lr * dC_dw1
    b1 -= lr * dC_db1

    return w1, b1, w2, b2, loss
def train_mlp_relu(w1, b1, w2, b2, data, labels, num_epoch=100, lr=0.01):
    """
    Entraîne le MLP avec ReLU pour un nombre donné d'époques.
    """
    train_accuracies = []
    one_hot_labels = one_hot(labels) # Convertir en one-hot pour l'entraînement
    
    for epoch in range(num_epoch):
        # Utiliser les labels one-hot pour la descente de gradient
        w1, b1, w2, b2, loss = learn_once_cross_entropy_relu(w1, b1, w2, b2, data, one_hot_labels, lr)
        
        # Calcul de la précision (pour le monitoring)
        a0 = data
        z1 = np.matmul(a0, w1) + b1
        a1 = relu(z1)
        z2 = np.matmul(a1, w2) + b2
        a2 = softmax(z2) 
        predictions_indices = np.argmax(a2, axis=1)
        
        # Comparer avec les labels originaux (non one-hot)
        accuracy = np.mean(predictions_indices == labels) 
        train_accuracies.append(accuracy)
        
    return w1, b1, w2, b2, train_accuracies
def run_mlp_training_relu(data_train, labels_train, data_test, labels_test, d_h=64,
                     num_epoch=100, lr=0.01):
    """ run MLP training with ReLU activation """
    # Initialize weights and biases
    d_in=data_train.shape[1]
    d_out=10
    w1 = np.random.randn(d_in, d_h) * 0.01
    b1 = np.zeros((1, d_h))
    w2 = np.random.randn(d_h, d_out) * 0.01
    b2 = np.zeros((1, d_out))
    # Train the MLP

    w1, b1, w2, b2, train_accuracies = train_mlp_relu(w1, b1, w2, b2, data_train, labels_train, num_epoch, lr)  
    # Test the MLP
    test_accuracy = test_mlp(w1, b1, w2, b2, data_test, labels_test)
    return train_accuracies, test_accuracy
def plot_mlp_accuracy_relu(data_train,labels_train,data_test, labels_test
                      ,d_h=64, learning_rate=0.1, num_epoch=100, title='mlp_relu'):
    train_accuracies, test_accuracy = run_mlp_training_relu(data_train, labels_train,data_test, labels_test,d_h,
                                                     num_epoch, learning_rate)
    print(f"\nFinal Test Accuracy: {test_accuracy:.4f}")
    plt.figure()
    plt.plot(range(1, num_epoch + 1), train_accuracies, label='Training Accuracy')
    plt.xlabel('Epochs')        
    plt.ylabel('Accuracy')
    plt.title('MLP with ReLU Training Accuracy over Epochs')
    plt.legend()
    plt.grid()
    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, f'{title}.png')
    plt.savefig(file_path)
    plt.show()