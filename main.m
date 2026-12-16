%% main.m - Test minimali per approx_sparse_mat (errore in norma di Frobenius)
% Esegue alcuni test su matrici sparse di dimensioni moderate per verificare
% il funzionamento di approx_sparse_mat.m e misurare l'errore di
% approssimazione in norma di Frobenius.

clear; clc; close all;
rng(42);  % Seed fisso per riproducibilita'

risultati = struct('nome', {}, 'n', {}, 'k', {}, 'err_abs', {}, 'err_rel', {}, 'tempo', {});

%% Test 1: Matrice sparsa con esatta k_true-sparsita' per riga
n1 = 150;
k_true = 4;

rows = repelem((1:n1).', k_true, 1);
cols = zeros(n1 * k_true, 1);
for i = 1:n1
    idx = (i - 1) * k_true + (1:k_true);
    cols(idx) = randperm(n1, k_true).';
end
vals = randn(n1 * k_true, 1);
A1 = sparse(rows, cols, vals, n1, n1);

fprintf('=== Test 1: Matrice esattamente %d-sparsa per riga (n = %d) ===\n', k_true, n1);
risultati(end+1) = esegui_test('Test 1 (esatta)', A1, k_true);
risultati(end+1) = esegui_test('Test 1 (k > k_true)', A1, k_true + 2);

%% Test 2: Matrice tridiagonale (Laplaciano 1D, sparsita' <= 3 per riga)
n2 = 200;
e = ones(n2, 1);
A2 = spdiags([-e, 2*e, -e], -1:1, n2, n2);

fprintf('\n=== Test 2: Matrice tridiagonale / Laplaciano 1D (n = %d) ===\n', n2);
risultati(end+1) = esegui_test('Test 2 (tridiag)', A2, 3);
risultati(end+1) = esegui_test('Test 2 (tridiag)', A2, 5);

%% Test 3: Matrice sparsa casuale (sprandn) al variare di k
n3 = 150;
densita = 0.03;  % ~4.5 elementi non nulli per riga in media
A3 = sprandn(n3, n3, densita);
k_vals = [2, 4, 6, 8, 10];

fprintf('\n=== Test 3: Matrice sprandn (n = %d, densita = %.2f) al variare di k ===\n', n3, densita);
err_rel_sweep = zeros(size(k_vals));
for idx = 1:numel(k_vals)
    r = esegui_test('Test 3 (sprandn)', A3, k_vals(idx));
    risultati(end+1) = r;
    err_rel_sweep(idx) = r.err_rel;
end

%% Riepilogo finale
fprintf('\n================================================================================\n');
fprintf('RIEPILOGO ERRORI IN NORMA DI FROBENIUS\n');
fprintf('================================================================================\n');
fprintf('%-22s | %5s | %4s | %-12s | %-12s | %8s\n', ...
    'Test', 'n', 'k', '||A-B||_F', 'Err. Rel.', 'Tempo(s)');
fprintf('--------------------------------------------------------------------------------\n');
for idx = 1:numel(risultati)
    r = risultati(idx);
    fprintf('%-22s | %5d | %4d | %12.4e | %12.4e | %8.3f\n', ...
        r.nome, r.n, r.k, r.err_abs, r.err_rel, r.tempo);
end
fprintf('================================================================================\n');

%% Grafico convergenza Test 3
figure;
semilogy(k_vals, err_rel_sweep, '-o', 'LineWidth', 1.5, 'MarkerSize', 6);
grid on;
xlabel('Parametro di sparsita'' k');
ylabel('Errore relativo ||A - B_{hat}||_F / ||A||_F');
title(sprintf('Test 3: Errore in norma di Frobenius su sprandn (n = %d, d = %.2f)', n3, densita));

%% Funzione locale di supporto
function res = esegui_test(nome, A, k)
    tic;
    B_hat = approx_sparse_mat(k, A, [], []);
    elapsed = toc;

    err_abs = norm(A - B_hat, 'fro');
    norm_A  = norm(A, 'fro');
    if norm_A > 0
        err_rel = err_abs / norm_A;
    else
        err_rel = 0;
    end

    fprintf('[%s] n=%d, k=%d -> ||A - B_hat||_F = %.4e, err_rel = %.4e (%.3f s)\n', ...
        nome, size(A, 1), k, err_abs, err_rel, elapsed);

    res = struct('nome', nome, 'n', size(A, 1), 'k', k, ...
        'err_abs', err_abs, 'err_rel', err_rel, 'tempo', elapsed);
end
