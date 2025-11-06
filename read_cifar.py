import pickle    
def read_cifar_batch(file):
    #lire le fichier data/cifar-10-batches-py
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    return dict
def load_cifar10_data(data_dir):
    #charger les 5 batches d'entrainement et le batch de test
    train_data = []
    train_labels = []
    for i in range(1, 6):
        batch = read_cifar_batch(f'{data_dir}/data_batch_{i}')
        train_data.append(batch[b'data'])
        train_labels += batch[b'labels']
    train_data = np.concatenate(train_data)
    train_labels = np.array(train_labels)

    test_batch = read_cifar_batch(f'{data_dir}/test_batch')
    test_data = test_batch[b'data']
    test_labels = np.array(test_batch[b'labels'])

    return (train_data, train_labels), (test_data, test_labels)