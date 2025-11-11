# Projet: Image Classification (TD 1)

Ce projet a été réalisé dans le cadre du TD 1 "Image Classification" du cours "Deep Learning & Artificial Intelligence".

## Description

L'objectif est d'implémenter et d'évaluer deux modèles de classification d'images (K-Nearest Neighbors et Multi-Layer Perceptron) en Python en utilisant `numpy`. Le jeu de données utilisé est CIFAR-10.

Le notebook `main_notebook.ipynb` compare ces implémentations personnalisées à leurs équivalents `scikit-learn` et explore des approches plus avancées :
* Classification sur descripteurs d'images (HOG, LBP).
* Validation croisée (K-Fold) pour évaluer la robustesse du MLP.
* Implémentation d'un Réseau de Neurones Convolutif (CNN) avec Keras/TensorFlow.

## Usage

**Prérequis :**
Assurez-vous que les bibliothèques suivantes sont installées :
`numpy`, `matplotlib`, `scikit-learn`, `scikit-image`, `tensorflow`

**Données :**
1.  Téléchargez le jeu de données CIFAR-10 (version Python) depuis : [https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)
2.  Créez un dossier `data/` à la racine du projet.
3.  Placez le dossier décompressé `cifar-10-batches-py` à l'intérieur de `data/`.

**Exécution :**
Ouvrez et exécutez les cellules du notebook `main_notebook.ipynb` pour voir toutes les étapes de l'analyse, de l'évaluation des modèles et de la génération des graphiques.

## Fichiers du projet

* `main_notebook.ipynb`: Notebook principal contenant les expériences et les conclusions.
* `read_cifar.py`: Fonctions pour lire et préparer les données CIFAR.
* `knn.py`: Implémentation du classifieur K-Nearest Neighbors.
* `mlp.py`: Implémentation du classifieur Multi-Layer Perceptron.
* `misc_fun.py`: Fonctions utilitaires (extraction HOG/LBP).
* `results/`: Dossier contenant les graphiques générés (`knn.png`, `mlp.png`, `cnn_training.png`, etc.).