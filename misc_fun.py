# Imports Scikit-Image pour HOG et LBP
from skimage.feature import hog
from skimage.feature import local_binary_pattern
from skimage.color import rgb2gray
import numpy as np
from read_cifar import *

def extract_hog_features(data_normalized):
    """
    Extrait les features HOG de toutes les images du dataset.
    'data_normalized' doit être le dataset (N, 3072) avec des valeurs de 0.0 à 1.0.
    """
    print("Début de l'extraction des features HOG...")
    features_list = []
    
    for image_vector in data_normalized:
        # 1. Re-formater en RGB
        r = image_vector[0:1024].reshape(32, 32)
        g = image_vector[1024:2048].reshape(32, 32)
        b = image_vector[2048:3072].reshape(32, 32)
        image_rgb = np.stack([r, g, b], axis=-1)
        
        # 2. Convertir en Gris
        image_gray = rgb2gray(image_rgb)
        
        # 3. Extraire HOG
        fd = hog(image_gray, orientations=8, 
                 pixels_per_cell=(4, 4),
                 cells_per_block=(1, 1), 
                 visualize=False)
        
        features_list.append(fd)
        
    print("Extraction HOG terminée.")
    return np.array(features_list)

def extract_lbp_features(data_normalized):
    """
    Extrait les features LBP de toutes les images du dataset.
    'data_normalized' doit être le dataset (N, 3072) avec des valeurs de 0.0 à 1.0.
    """
    print("Début de l'extraction des features LBP...")
    features_list = []
    
    for image_vector in data_normalized:
        r = image_vector[0:1024].reshape(32, 32)
        g = image_vector[1024:2048].reshape(32, 32) 
        b = image_vector[2048:3072].reshape(32, 32)
        image_rgb = np.stack([r, g, b], axis=-1)
        image_gray = rgb2gray(image_rgb)
        
        # --- CORRECTION DE L'ERREUR ---
        # local_binary_pattern renvoie un seul array, pas un tuple.
        lbp = local_binary_pattern(image_gray, P=8, R=1, method='uniform')
        
        # Histogramme des patterns LBP
        (hist, _) = np.histogram(lbp.ravel(),
                                 bins=np.arange(0, 10),
                                 range=(0, 9))
        # Normalisation de l'histogramme
        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-7)
        features_list.append(hist)
        
    print("Extraction LBP terminée.")
    return np.array(features_list)

def load_cifar_training_data(file_path):
    """Charge et combine les 5 batches d'entraînement (50 000 images)."""
    data = []
    labels = []
    for i in range(1, 6):
        batch_file = f'{file_path}/data_batch_{i}'
        batch_data, batch_labels = read_cifar_batch(batch_file)
        data.append(batch_data)
        labels.append(batch_labels)
    
    data = np.vstack(data)
    labels = np.concatenate(labels)
    return data, labels

def load_cifar_test_data(file_path):
    """Charge le batch de test final (10 000 images)."""
    test_batch_file = f'{file_path}/test_batch'
    test_data, test_labels = read_cifar_batch(test_batch_file)
    return test_data, test_labels