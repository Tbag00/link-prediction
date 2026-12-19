%% Benchmark scalabilità SpaMRAM
clear; clc; close all;
rng(67);

% N_list   = [10000, 20000, 30000, 50000]; %, 75000, 100000]; % decisamente troppo costoso
% k_ratios = [0.001, 0.005, 0.01, 0.02, 0.05];
% t_list   = 0.2:0.2:1;

N_list   = [500, 1000, 2000, 5000];
k_ratios = [0.001, 0.005, 0.01];
t_list   = [1, 0.5, 0.2]; % t = 1 per primo, così vedi subito l'output

numN = length(N_list);
numK = length(k_ratios);
numT = length(t_list);

time_res = nan(numN, numK, numT);
nnz_res  = nan(numN, numK, numT);

fprintf('Avvio benchmark: %d dimensioni x %d densità x %d valori di t\n\n', ...
    numN, numK, numT);

for iN = 1:numN
    n = N_list(iN);

    for iK = 1:numK
        rho = k_ratios(iK);
        k = max(1, round(rho * n)); % numero di zeri

        % Matrice sparsa simmetrica definita positiva
        A = sprandsym(n, k);
        d = sum(abs(A), 2) + 1;
        A = A + spdiags(d, 0, n, n);

        for iT = 1:numT
            t = t_list(iT);
            fprintf('Start: n=%5d | rho=%.3f | k=%4d | t=%.1f ... ', n, rho, k, t);
            tic;
            B = approx_sparse_mat(A, k, t);
            time_res(iN, iK, iT) = toc;
            nnz_res(iN, iK, iT)  = nnz(B);
            fprintf('done in %.2fs | nnz(B)=%d\n', time_res(iN, iK, iT), nnz_res(iN, iK, iT));

            save('results_spamram.mat', 'N_list', 'k_ratios', 't_list', 'time_res', 'nnz_res');
        end
    end
end
