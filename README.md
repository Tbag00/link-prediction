# Link Prediction — Massimi di $f(A)$

Progetto MATLAB per stimare le $p$ componenti di modulo massimo di $f(A)$ (nei test $f(A) = A^t$) a partire da una matrice sparsa $A$, senza calcolare esplicitamente $f(A)$.

## Approcci implementati

1. **Krylov + SpaMRAM + `alg51`** (`p_max_spamram.m`): approssima la matrice sparsa $f(A)$ tramite compressed sensing riga per riga (`SpaMRAM` + `CoSaMP`) e prodotti matrice-matrice basati su spazi di Krylov razionali (`rktoolbox`), poi ne estrae i massimi con `alg51`.
2. **`alg51` + Krylov** (`alg51.m`): applica direttamente l'algoritmo randomizzato di ricerca dei massimi sostituendo i prodotti matrice-matrice con l'approssimazione di Krylov razionale.

## File principali

| File | Descrizione |
| --- | --- |
| `mat_mat_prod_approx.m`, `mat_vec_prod_approx.m` | Approssimazione di $f(A)v$ con Krylov razionale (`rkfit`, `rat_krylov`) |
| `SpaMRAM.m`, `approx_sparse_mat.m`, `CoSaMP.m` | Ricostruzione sparsa di $f(A)$ tramite compressed sensing |
| `alg51.m` | Ricerca randomizzata dei $p$ elementi di modulo massimo |
| `p_max_spamram.m` | Pipeline completa SpaMRAM + `alg51` |
| `script.m`, `test.m`, `debug.m` | Script di test e verifica |
| `test_spamram.m`, `plot_spamram.m` | Benchmark di scalabilità SpaMRAM e plot |
| `poster.pdf` | Poster riassuntivo del progetto |
| `rktoolbox/` | Dipendenza inclusa per gli spazi di Krylov razionali |

## Utilizzo rapido

```matlab
addpath(genpath('rktoolbox'));

% Approccio diretto: alg51 con Krylov su f(A) = A^0.5
[gamma, i, j, it] = alg51(A, p, 10, 20, 0.5, true);

% Approccio SpaMRAM + alg51 (restituisce il valore massimo stimato)
p_max = p_max_spamram(A, k, 0.5, p);
```

Per riprodurre i test: eseguire `script.m` per alg51, oppure `test_spamram.m` seguito da `plot_spamram.m`.

> **Nota:** i test sono stati eseguiti su matrici reali simmetriche (definite positive per potenze frazionarie $t \in (0,1)$).

## Riferimenti

- N. J. Higham, S. D. Relton, *Estimating the Largest Elements of a Matrix*, 2016.
- T. Park, Y. Nakatsukasa, *Approximating Sparse Matrices and their Functions using Matrix-vector products*, 2026.

## Autori

Tommaso Bagiana, Lucia Concettoni, Natalia Conte, Bianca Perugini, Pietro Volpi — Dipartimento di Matematica e Informatica, Perugia (2026).
