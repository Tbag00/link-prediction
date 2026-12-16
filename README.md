# SpaMRAM — Approssimazione di Matrici Sparse e Funzioni di Matrice

Implementazione in MATLAB dell'algoritmo **SpaMRAM** (*Sparse Matrix Recovery Algorithm using Matvecs*, Algoritmo 1) basato su tecniche di *Compressed Sensing* (tramite il risolutore greedy **CoSaMP**), tratto dall'articolo *"Approximating Sparse Matrices and their Functions using Matrix-vector products"* di Taejun Park e Yuji Nakatsukasa.

---

## Panoramica del progetto

L'obiettivo dell'algoritmo è approssimare una matrice sparsa $A \in \mathbb{R}^{n \times n}$ oppure una funzione di matrice $B = f(A)$ (come $e^A$, $\sqrt{A}$ o $\log(A)$) utilizzando **esclusivamente prodotti matrice-vettore** ($x \mapsto Bx$), senza dover formare o memorizzare esplicitamente l'intera matrice densa.

Ogni riga di $B$ viene ricostruita indipendentemente come un segnale $k$-sparso risolvendo un problema di *Compressed Sensing* tramite una matrice di sensing gaussiana $Y \in \mathbb{R}^{n \times s}$ con entrate i.i.d. $\mathcal{N}(0, s^{-1})$.

---

## Struttura del codice (`main.m`)

* **Script principale (`main.m`)**:
  Esegue un benchmark sintetico su matrici sparse $n \times n$ al variare del parametro di sparsità $k$, mediando l'errore relativo in norma spettrale $\|A - \hat{B}\|_2 / \|A\|_2$ su più esecuzioni casuali e generando il relativo grafico semilogaritmico.
* **`approx_sparse_mat(k, A, f, CS)`**:
  Funzione wrapper di alto livello che:
  1. Configura l'operatore matrice-vettore `mvp` per $A$ (se `f` è vuoto) o per $f(A)$ (predisposto per l'integrazione con metodi di Krylov).
  2. Calcola il numero di misurazioni $s = \lceil 2k \log(n/k) \rceil$, assicurando il vincolo $s \ge 4k$ richiesto da `CoSaMP` ($k < s/3$) e il limite $s \le n$.
  3. Genera la matrice di sensing gaussiana `Y = randn(n, s) / sqrt(s)` e richiama `SpaMRAM`.
* **`SpaMRAM(mvp, Y, k, CS)`**:
  Implementa l'Algoritmo 1 del paper: calcola il blocco di misure $F_s = \text{mvp}(Y) \in \mathbb{R}^{n \times s}$ e ricostruisce riga per riga $\hat{B}(i, :)$ risolvendo $y_i = Y^T b_i^T$.
* **`CoSaMP(A, b, k, errFcn, opts)`**:
  Risolutore greedy (*Compressive Sampling Matching Pursuit*) per la ricostruzione di vettori $k$-sparsi.

---

## Requisiti ed Esecuzione

* **Requisiti**: MATLAB (testato su versioni R2021a e successive; non richiede toolbox aggiuntivi per lo script base).
* **Avvio**:
  1. Apri MATLAB nella cartella contenente `main.m`.
  2. Esegui il comando:
     ```matlab
     main
     ```
  3. Verranno stampati a console gli errori relativi medi per ciascun valore di `k` e mostrato il grafico di convergenza.

---

## Note sui parametri principali

| Parametro | Descrizione | Vincoli consigliati |
| :--- | :--- | :--- |
| `n` | Dimensione della matrice quadrata ($n \times n$) | $n \gg k$ |
| `k` | Numero massimo di elementi dominanti recuperati per riga | $4k < n$ |
| `s` | Numero di prodotti matrice-vettore (colonne di $Y$) | $s = \max(\lceil 2k \log(n/k) \rceil, 4k) \le n$ |
| `tol` | Tolleranza di arresto del residuo in `CoSaMP` | `1e-10` |