function p_max = p_max_spamram(A, k, t, p)
    % A: matrice simmetrica sparsa
    % k: sparsità della matrice
    % t: potenza t \in (0, 1)
    % p: numero di elementi da restituire
    addpath(genpath('rktoolbox'));

    fA = approx_sparse_mat(A, k, t);
    fprintf('fA -> sparsa: %d | nnz: %d\n', issparse(fA), nnz(fA));

    [max_value, i, j] = alg51(fA, 1, 10, 20);
    fprintf('max: %.4e in (%d, %d)\n', max_value, i, j);

    p_max = max_value;
end
% --- 5. Confronto con il massimo esatto di A^t ---
fprintf('\n=== VERIFICA MASSIMO ESATTO ===\n');
At_exact = full(A)^t;
[exact_max, lin_idx] = max(abs(At_exact(:)));   % usa max(At_exact(:)) se non vuoi il modulo
[exact_i, exact_j] = ind2sub(size(At_exact), lin_idx);
exact_val = At_exact(exact_i, exact_j);

fprintf('Esatto:   %.6e in (%d, %d)\n', exact_val, exact_i, exact_j);
fprintf('SpaMRAM:  %.6e in (%d, %d)\n', p_max, exact_i, exact_j); % confronta con l'indice stampato da p_max_spamram
fprintf('Err rel:  %.4e\n', abs(p_max - exact_val) / abs(exact_val));

% Controllo opzionale: quanto vale l'errore rispetto al massimo in valore assoluto
fprintf('Valore esatto nella cella scelta da SpaMRAM: ');
