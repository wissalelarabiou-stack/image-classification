import pickle
import numpy as np   

def read_cifar_batch(file):
    with open(file, 'rb') as fo:
        batch = pickle.load(fo, encoding='bytes')
    data = batch[b'data'].astype(np.float32)
    labels = np.array(batch[b'labels'], dtype=np.int64)
    return data, labels

def read_cifar(file_path):
    for i in range(1, 6):
        batch_file = f'{file_path}/data_batch_{i}'
        batch_data, batch_labels = read_cifar_batch(batch_file)
        if i == 1:
            data = batch_data
            labels = batch_labels
        else:
            data = np.vstack((data, batch_data))
            labels = np.concatenate((labels, batch_labels))
    test_batch_file = f'{file_path}/test_batch'
    test_data, test_labels = read_cifar_batch(test_batch_file)
    data = np.vstack((data, test_data))
    labels = np.concatenate((labels, test_labels))
    return data, labels
  
def split_dataset(data, labels, split=0.9,random_state=42):
    np.random.seed(random_state)  # For reproducibility
    total_size = data.shape[0]
    train_size = int(total_size * split)
    indices = np.arange(total_size)
    np.random.shuffle(indices)
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]
    data_train = data[train_indices]
    labels_train = labels[train_indices]
    data_test = data[test_indices]
    labels_test = labels[test_indices]
    return (data_train, labels_train), (data_test, labels_test)