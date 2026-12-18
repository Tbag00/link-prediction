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
