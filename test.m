% altro test per alg 51
% Matrice gigante a blocchi diagonali permutata (Ground Truth esatta)
clear; clc; rng(67);

n = 100000;          % Dimensione totale della matrice (scegli un multiplo di m)
m = 500;            % Dimensione del singolo blocco
k = n / m;          % Numero di blocchi
p = 5;
alpha = 10;          % t = ceil(alpha * p) = 20
itmax = 20;
exp_t = 0.5;

% Costruzione blocco piccolo simmetrico definito positivo con picchi distinti
e = ones(m, 1);
d = 3 + 5 * rand(m, 1);
A_small = spdiags([-e, d, -e], -1:1, m, m);

% Ground truth esatta sul blocco piccolo (calcolata UNA volta sola)
fA_small = full(A_small)^exp_t;
[g_max_block, idx_max_block] = maxk(abs(fA_small(:)), 1);
[r_b, c_b] = ind2sub([m, m], idx_max_block);

% I p massimi globali di A_big sono quel picco ripetuto k volte (uno per blocco)
gex = repmat(g_max_block, p, 1);

% Matrice gigante a blocchi + permutazione casuale
A_big = kron(speye(k), A_small);
perm = randperm(n);
inv_perm = zeros(n, 1);
inv_perm(perm) = 1:n;

A = A_big(perm, perm);

% Coordinate reali di tutti i k picchi equivalenti dopo la permutazione
all_i_big = r_b + (0:k-1)' * m;
all_j_big = c_b + (0:k-1)' * m;
all_i_ex = inv_perm(all_i_big);
all_j_ex = inv_perm(all_j_big);

% Esecuzione Algoritmo 5.1
tic;
[g51, i51, j51, it51] = alg51(A, p, alpha, itmax);
elapsed = toc;

% Valutazione
hits = sum(ismember([i51, j51], [all_i_ex, all_j_ex], 'rows'));
psi = mean(g51 ./ gex);

fprintf('TEST 1 (Blocchi %dx%d) -> hit: %d/%d | Psi: %.4f | it: %d | tempo: %.2f s\n', ...
    n, n, hits, p, psi, it51, elapsed);
