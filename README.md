# README: Algoritmo DBSCAN - Spiegazione Didattica

## 1. Introduzione e Teoria

### Cos'è DBSCAN?
DBSCAN (Density-Based Spatial Clustering of Applications with Noise) è un algoritmo di clustering basato sulla densità dei dati. A differenza di algoritmi come K-Means che cercano di dividere i dati in sfere, DBSCAN identifica cluster come aree ad alta densità separate da aree a bassa densità. La sua forza principale è che può trovare cluster di forma arbitraria e identificare automaticamente i punti rumore (outlier).

### Come funziona in modo semplice
Immagina di essere in un campo di notte con delle lucciole:
- **Punto Core**: Una lucciola circondata da molte altre lucciole vicine (alta densità)
- **Punto Bordo**: Una lucciola vicina a un gruppo, ma non abbastanza circondata
- **Rumore**: Una lucciola solitaria, lontana da tutti gli altri

DBSCAN esplora il campo partendo da una lucciola qualsiasi:
1. Conta quante lucciole sono entro una certa distanza (eps)
2. Se trova abbastanza lucciole vicine (min_samples), forma un nuovo gruppo
3. Espande il gruppo includendo tutte le lucciole raggiungibili da quelle iniziali
4. Le lucciole solitarie rimangono non classificate (rumore)

### Concetti fondamentali
- **eps (ε)**: Il raggio di ricerca attorno a ogni punto
- **min_samples**: Il numero minimo di punti necessari per formare un cluster denso
- **Punto Core**: Punto con almeno `min_samples` punti nel suo intorno eps
- **Punto Bordo**: Punto nel cluster ma non abbastanza denso per essere core
- **Rumore**: Punto che non appartiene a nessun cluster

### Esempio pratico visuale
Consideriamo punti su un piano:
```
• • •     • • •
• • •     • • •
          • • •

•     •         •
```
I primi due gruppi sono cluster (alta densità), i punti isolati sono rumore.

## 2. Dati Utilizzati (Input/Output)

### Dataset MNIST
Il codice utilizza il dataset **MNIST** (Modified National Institute of Standards and Technology), uno dei dataset più famosi nel machine learning.

**Cos'è MNIST?**
- Contiene immagini di cifre scritte a mano da 0 a 9
- Ogni immagine è 28×28 pixel in scala di grigi
- 70.000 immagini totali (60.000 train + 10.000 test nel dataset originale)

### Input del nostro script
Dopo il campionamento e la divisione:
- **Dimensione iniziale**: 7.000 immagini campionate casualmente
- **Divisione**: 70% training (4.900 immagini), 30% test (2.100 immagini)
- **Forma originale**: Ogni immagine è un vettore di 784 valori (28×28 pixel)
- **Valori dei pixel**: Interi da 0 a 255 (0=nero, 255=bianco)

### Esempio numerico di un'immagine MNIST
Un'immagine 28×28 viene appiattita in un vettore di 784 valori:
```
Pixel 1: 0    (angolo in alto a sinistra, solitamente sfondo)
Pixel 2: 0
Pixel 3: 15   (inizia il tratto della cifra)
...
Pixel 784: 0  (angolo in basso a destra)
```

### Preprocessing applicato
1. **StandardScaler**: Normalizza ogni feature (pixel) a media 0 e deviazione standard 1

$$
\text{pixel\_scaled} = \frac{\text{pixel\_originale} - \text{media}}{\text{deviazione\_standard}}
$$

2. **PCA**: Riduce da 784 dimensioni a circa 150-200 dimensioni mantenendo il 95% della varianza

### Output atteso
L'output di DBSCAN non è la cifra (0-9) ma un'etichetta di cluster:
- **Numeri positivi**: ID del cluster (0, 1, 2, ...)
- **-1**: Punto rumore (non assegnato a nessun cluster)

L'ideale sarebbe che cluster diversi corrispondano a cifre diverse, ma DBSCAN non conosce le etichette vere.

## 3. Analisi del Codice

### 3.1 Importazioni e Setup
```python
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn import metrics
import matplotlib.pyplot as plt
```
Queste librerie forniscono:
- `numpy`: Operazioni matematiche efficienti
- `sklearn.cluster.DBSCAN`: Implementazione dell'algoritmo
- `matplotlib`: Visualizzazione dei risultati

### 3.2 Caricamento e Preparazione Dati
```python
X, y = fetch_openml('mnist_784', version=1, return_X_y=True, parser='auto')
```
Carica MNIST da OpenML. `X` contiene le immagini, `y` le etichette (0-9).

```python
indices = np.random.choice(np.arange(len(X)), size=7000, replace=False)
```
Campiona 7.000 punti casuali per ridurre il tempo di calcolo.

### 3.3 Divisione Train/Test
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
```
Divide i dati in:
- **Training set**: 70% (4.900 immagini) per trovare i cluster
- **Test set**: 30% (2.100 immagini) per valutare la generalizzazione

Il parametro `stratify=y` mantiene la proporzione originale delle cifre.

### 3.4 Preprocessing
**Standardizzazione**:
```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
```
Trasforma ogni pixel in modo che abbia media 0 e varianza 1. Questo è cruciale per DBSCAN che usa distanze euclidee.

**PCA (Principal Component Analysis)**:
```python
pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
```
Riduce la dimensionalità mantenendo il 95% dell'informazione. Da 784 dimensioni si passa a circa:

$$
\text{dimensioni\_finali} \approx 150\text{-}200
$$

La PCA aiuta perché:
1. Riduce il "curse of dimensionality"
2. Accelera i calcoli delle distanze
3. Migliora la qualità del clustering

### 3.5 Stima del Parametro eps
```python
def estimate_eps(data, min_samples):
    neigh = NearestNeighbors(n_neighbors=min_samples)
    nbrs = neigh.fit(data)
    distances, _ = nbrs.kneighbors(data)
    k_distances = np.sort(distances[:, min_samples-1])
```
Questa funzione crea il **k-distance graph**:
1. Per ogni punto, trova la distanza dal suo `min_samples`-esimo vicino
2. Ordina queste distanze in modo crescente
3. Traccia il grafico per trovare il "gomito"

Il valore di eps viene scelto al gomito della curva. Nel codice:
```python
eps = np.percentile(k_distances, 90)  # Valore iniziale
eps = 6.0  # Valore manuale basato sull'osservazione
```

### 3.6 Calcolo di min_samples
```python
min_samples = 2 * X_train_pca.shape[1]
```
Usa una regola empirica: `min_samples = 2 × dimensione_dei_dati`. Con PCA a ~150 dimensioni:
$$
\text{min\_samples} \approx 300
$$

### 3.7 Applicazione di DBSCAN
```python
dbscan = DBSCAN(eps=eps, min_samples=min_samples, metric='euclidean', n_jobs=-1)
clusters_train = dbscan.fit_predict(X_train_pca)
```
L'algoritmo esegue questi passi internamente:

1. **Inizializzazione**: Tutti i punti sono non visitati
2. **Selezione punto**: Prende un punto non visitato
3. **Query regione**: Trova tutti i punti dentro eps
4. **Verifica core**: Se ha ≥ min_samples vicini, forma un nuovo cluster
5. **Espansione**: Aggiunge ricorsivamente tutti i punti raggiungibili
6. **Rumore**: I punti non raggiungibili diventano rumore (-1)

### 3.8 Valutazione dei Cluster
**Metriche senza etichette vere** (validazione interna):

1. **Silhouette Score**: Misura quanto un punto è simile al proprio cluster rispetto ad altri cluster

$$
s(i) = \frac{b(i) - a(i)}{\max\{a(i), b(i)\}}
$$

dove:
- $a(i)$ = distanza media da tutti gli altri punti nello stesso cluster
- $b(i)$ = distanza media dal cluster più vicino diverso dal proprio

2. **Calinski-Harabasz Index**: Rapporto tra dispersione tra cluster e dentro i cluster

$$
CH = \frac{\text{trace}(B_k) / (k-1)}{\text{trace}(W_k) / (n-k)}
$$

dove:
- $B_k$ = matrice di dispersione tra cluster
- $W_k$ = matrice di dispersione dentro i cluster
- $k$ = numero di cluster
- $n$ = numero di punti

3. **Davies-Bouldin Index**: Media delle similarità tra ogni cluster e il suo cluster più simile

$$
DB = \frac{1}{k} \sum_{i=1}^k \max_{j \neq i} \left( \frac{s_i + s_j}{d(c_i, c_j)} \right)
$$

dove:
- $s_i$ = dispersione media nel cluster i
- $d(c_i, c_j)$ = distanza tra centroidi dei cluster i e j

**Metriche con etichette vere** (solo per punti non rumorosi):

1. **Adjusted Rand Index (ARI)**: Misura l'accordo tra due assegnazioni

$$
ARI = \frac{\text{RI} - \text{RI\_atteso}}{\max(\text{RI}) - \text{RI\_atteso}}
$$

2. **Adjusted Mutual Information (AMI)**: Informazione mutua normalizzata

### 3.9 Predizione su Nuovi Dati
DBSCAN non ha un metodo `.predict()` standard perché è un algoritmo di clustering. Il codice implementa una strategia personalizzata:

```python
def predict_dbscan(model, X_new, X_train, clusters_train):
    # Identifica i punti core del training
    core_samples_mask = np.zeros_like(clusters_train, dtype=bool)
    core_samples_mask[model.core_sample_indices_] = True
    core_points = X_train[core_samples_mask]
    core_labels = clusters_train[core_samples_mask]
    
    # Trova il core point più vicino per ogni nuovo punto
    neigh = NearestNeighbors(n_neighbors=1, metric=model.metric)
    neigh.fit(core_points)
    distances, indices = neigh.kneighbors(X_new)
    
    # Assegna l'etichetta solo se entro eps
    pred_labels = np.where(distances.ravel() <= model.eps,
                           core_labels[indices.ravel()],
                           -1)
    return pred_labels
```

Questa funzione:
1. Estrae i punti core dal training
2. Per ogni nuovo punto, trova il core point più vicino
3. Assegna lo stesso cluster se la distanza ≤ eps
4. Altrimenti, classifica come rumore (-1)

### 3.10 Visualizzazione
```python
if X_train_pca.shape[1] > 2:
    pca_vis = PCA(n_components=2, random_state=42)
    X_train_vis = pca_vis.fit_transform(X_train_pca)
```
Se i dati hanno più di 2 dimensioni dopo PCA, applica un'ulteriore PCA a 2 componenti per la visualizzazione.

I grafici mostrano:
- **Training set**: Cluster trovati durante l'addestramento
- **Test set**: Cluster assegnati tramite la funzione di predizione
- **Colori diversi**: Cluster differenti
- **Punti grigi/nere**: Rumore (etichetta -1)

### 3.11 Riepilogo Finale
Il codice produce statistiche come:
- Numero di cluster trovati
- Percentuale di punti rumore
- Metriche di valutazione
- Visualizzazione 2D dei risultati

**Parametri chiave usati**:
- `eps = 6.0`: Raggio di ricerca
- `min_samples ≈ 300`: Punti minimi per un cluster
- `metric = 'euclidean'`: Distanza euclidea standard

**Risultati tipici**:
- 10-15 cluster (idealmente uno per cifra, ma spesso di più)
- 10-30% di punti rumore (tipico per MNIST)
- ARI/AMI intorno a 0.3-0.6 (moderato accordo con le cifre vere)