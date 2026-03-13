import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn import metrics
import matplotlib.pyplot as plt

# Caricamento dataset MNIST (ideale per clustering per la sua struttura)
# MNIST contiene immagini di cifre scritte a mano, adatto per testare DBSCAN su dati ad alta dimensionalità
print("Scaricamento dataset MNIST...")
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, parser='auto')
X = X.to_numpy() if isinstance(X, pd.DataFrame) else X
y = y.to_numpy() if isinstance(y, pd.Series) else y
y = y.astype(int)

# Per limitare il tempo di calcolo, campioniamo un sottoinsieme dei dati
print("Campionamento di un sottoinsieme per velocità di esecuzione...")
indices = np.random.choice(np.arange(len(X)), size=7000, replace=False)
X = X[indices]
y = y[indices]

# Divisione in train e test set (per clustering, spesso si usa tutto il dataset)
# Tuttavia, per valutare le etichette predette, manteniamo una separazione
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Preprocessing: scaling delle features essenziale per DBSCAN basato su distanze
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Riduzione della dimensionalità con PCA per migliorare le performance di DBSCAN
# e per la visualizzazione (opzionale ma raccomandato per dataset come MNIST)
from sklearn.decomposition import PCA
print("Applicazione PCA per riduzione dimensionalità...")
pca = PCA(n_components=0.95, random_state=42)  # Mantiene il 95% della varianza
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)
print(f"Numero di componenti dopo PCA: {X_train_pca.shape[1]}")

# Stima del parametro eps (distanza) usando la tecnica del k-distance graph
def estimate_eps(data, min_samples):
    neigh = NearestNeighbors(n_neighbors=min_samples)
    nbrs = neigh.fit(data)
    distances, _ = nbrs.kneighbors(data)
    k_distances = np.sort(distances[:, min_samples-1])
    plt.figure(figsize=(8,5))
    plt.plot(k_distances)
    plt.xlabel('Indice del punto (ordinato)')
    plt.ylabel(f'Distanza del {min_samples}-esimo vicino')
    plt.title('Stima del parametro eps')
    plt.grid()
    plt.show()
    # Il 'gomito' della curva suggerisce un valore per eps
    # Per MNIST ridotto, un valore tipico può essere intorno a 5-7
    return np.percentile(k_distances, 90)  # Valore di default approssimativo

# Parametri DBSCAN
min_samples = 2 * X_train_pca.shape[1]  # Regola empirica: 2 * dimensione
print(f"min_samples calcolato: {min_samples}")
eps = estimate_eps(X_train_pca, min_samples=min_samples)
print(f"eps stimato (percentile 90): {eps:.2f}")
# Aggiustamento manuale basato sulla stima visiva del grafico (commentare se non interattivo)
eps = 6.0
print(f"eps utilizzato: {eps}")

# Applicazione di DBSCAN sul training set
dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean', n_jobs=-1)
clusters_train = dbscan.fit_predict(X_train_pca)

# Numero di cluster trovati (escluso il rumore, etichetta -1)
n_clusters = len(set(clusters_train)) - (1 if -1 in clusters_train else 0)
n_noise = list(clusters_train).count(-1)
print(f"Numero di cluster stimati: {n_clusters}")
print(f"Numero di punti classificati come rumore: {n_noise}")

# Valutazione dei cluster usando metriche di validazione interna (senza etichette vere)
# Silhouette Score: richiede almeno 2 cluster e non solo rumore
if n_clusters > 1:
    silhouette = metrics.silhouette_score(X_train_pca, clusters_train)
    print(f"Silhouette Coefficient: {silhouette:.3f}")
else:
    print("Silhouette Coefficient: non calcolabile (cluster < 2)")

# Calinski-Harabasz Index
if n_clusters > 1:
    calinski = metrics.calinski_harabasz_score(X_train_pca, clusters_train)
    print(f"Calinski-Harabasz Index: {calinski:.3f}")

# Davies-Bouldin Index (più basso è meglio)
if n_clusters > 1:
    davies = metrics.davies_bouldin_score(X_train_pca, clusters_train)
    print(f"Davies-Bouldin Index: {davies:.3f}")

# Valutazione rispetto alle etichette vere (se disponibili, come in MNIST)
# Attenzione: DBSCAN non assegna ogni punto a un cluster, quindi allineiamo le etichette
# Usiamo Adjusted Rand Index (ARI) e Adjusted Mutual Info (AMI) per i punti non rumorosi
non_noise_mask = clusters_train != -1
if np.sum(non_noise_mask) > 0:
    ari = metrics.adjusted_rand_score(y_train[non_noise_mask], clusters_train[non_noise_mask])
    ami = metrics.adjusted_mutual_info_score(y_train[non_noise_mask], clusters_train[non_noise_mask])
    print(f"Adjusted Rand Index (solo punti non rumorosi): {ari:.3f}")
    print(f"Adjusted Mutual Info (solo punti non rumorosi): {ami:.3f}")

# Applicazione sul test set (predizione dei cluster per nuovi dati)
# DBSCAN non ha metodo .predict, usiamo NearestNeighbors per assegnare cluster esistenti
def predict_dbscan(model, X_new, X_train, clusters_train):
    # Crea un NearestNeighbors sui punti core del training
    core_samples_mask = np.zeros_like(clusters_train, dtype=bool)
    core_samples_mask[model.core_sample_indices_] = True
    core_points = X_train[core_samples_mask]
    core_labels = clusters_train[core_samples_mask]
    if len(core_points) == 0:
        return np.full(X_new.shape[0], -1)
    neigh = NearestNeighbors(n_neighbors=1, metric=model.metric)
    neigh.fit(core_points)
    distances, indices = neigh.kneighbors(X_new)
    # Assegna l'etichetta del core point più vicino se entro eps, altrimenti rumore
    pred_labels = np.where(distances.ravel() <= model.eps,
                           core_labels[indices.ravel()],
                           -1)
    return pred_labels

clusters_test = predict_dbscan(dbscan, X_test_pca, X_train_pca, clusters_train)

# Valutazione sul test set (se etichette vere disponibili)
non_noise_test_mask = clusters_test != -1
if np.sum(non_noise_test_mask) > 0:
    ari_test = metrics.adjusted_rand_score(y_test[non_noise_test_mask], clusters_test[non_noise_test_mask])
    ami_test = metrics.adjusted_mutual_info_score(y_test[non_noise_test_mask], clusters_test[non_noise_test_mask])
    print(f"\nTest set - Adjusted Rand Index (solo punti non rumorosi): {ari_test:.3f}")
    print(f"Test set - Adjusted Mutual Info (solo punti non rumorosi): {ami_test:.3f}")

# Visualizzazione dei cluster (solo se dimensione <=2, altrimenti usiamo ulteriore PCA a 2D)
if X_train_pca.shape[1] > 2:
    pca_vis = PCA(n_components=2, random_state=42)
    X_train_vis = pca_vis.fit_transform(X_train_pca)
    X_test_vis = pca_vis.transform(X_test_pca)
else:
    X_train_vis = X_train_pca
    X_test_vis = X_test_pca

# Plot training set clusters
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
scatter = plt.scatter(X_train_vis[:,0], X_train_vis[:,1], c=clusters_train, cmap='tab20', s=10, alpha=0.6)
plt.colorbar(scatter, boundaries=np.arange(-0.5, max(clusters_train)+1.5, 1)).set_ticks(np.arange(-1, max(clusters_train)+1))
plt.title(f'DBSCAN Clustering (Train)\nCluster: {n_clusters}, Rumore: {n_noise}')
plt.xlabel('Componente Principale 1')
plt.ylabel('Componente Principale 2')

# Plot test set clusters
plt.subplot(1,2,2)
scatter = plt.scatter(X_test_vis[:,0], X_test_vis[:,1], c=clusters_test, cmap='tab20', s=10, alpha=0.6)
plt.colorbar(scatter, boundaries=np.arange(-0.5, max(clusters_test)+1.5, 1)).set_ticks(np.arange(-1, max(clusters_test)+1))
plt.title(f'DBSCAN Clustering (Test)')
plt.xlabel('Componente Principale 1')
plt.ylabel('Componente Principale 2')
plt.tight_layout()
plt.show()

# Statistiche di riepilogo
print("\n=== RIEPILOGO ===")
print(f"Shape training set originale: {X_train.shape}")
print(f"Shape training set dopo PCA: {X_train_pca.shape}")
print(f"Parametri DBSCAN: eps={eps}, min_samples={min_samples}")
print(f"Cluster trovati (train): {n_clusters}")
print(f"Punti rumore (train): {n_noise} ({n_noise/len(clusters_train)*100:.1f}%)")
print(f"Punti rumore (test): {list(clusters_test).count(-1)} ({list(clusters_test).count(-1)/len(clusters_test)*100:.1f}%)")