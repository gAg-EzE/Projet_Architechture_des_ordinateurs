# Projet : Architecture des Ordinateurs et Optimisation

Ce dépôt contient des projets et des scripts de démonstration axés sur l'optimisation des performances, le calcul scientifique et la programmation bas niveau en lien avec l'architecture des ordinateurs.

## Contenu du Dépôt

* **`matrice_mult_avx512.c`** : Implémentation en C d'une multiplication de matrices optimisée à l'aide des instructions vectorielles SIMD AVX-512 (Advanced Vector Extensions). Ce script illustre l'exploitation du parallélisme au niveau des données pour maximiser les performances de calcul.
* **`pi_approximation.py`** : Estimation de $\pi$ par la méthode de Monte-Carlo en Python avec MPI (`mpi4py`). Le processus 0 sert de serveur : il cumule les tirages envoyés par les autres processus et leur dit quand s'arrêter.

## Prérequis et Compilation

### 1. Pour la partie C (AVX-512)
Pour compiler et exécuter le code en C, vous avez besoin d'un processeur compatible avec les instructions AVX-512 et d'un compilateur compatible (GCC ou Clang) :

```bash
# Compilation avec les options d'optimisation et d'activation d'AVX-512
gcc -O3 -mavx512f matrice_mult_avx512.c -o matrice_mult_avx512

# Exécution
./matrice_mult_avx512
```

Le programme compare la version naïve et la version AVX-512, vérifie que les résultats concordent et affiche les deux temps. Sans processeur AVX-512, il peut tourner sous l'émulateur Intel SDE : `./sde64 -icl -- ./matrice_mult_avx512`.

### 2. Pour la partie Python (MPI)

Il faut une implémentation MPI (Open MPI ou MPICH), `numpy` et `mpi4py` :

```bash
pip install numpy mpi4py

# Au moins 2 processus : ici 1 serveur et 4 clients
mpirun -np 5 python3 pi_approximation.py
```
