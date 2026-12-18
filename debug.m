% debug_p_max_spamram.m
clear; clc;

% --- 1. Crea una matrice simmetrica sparsa di test (sostituisci con la tua A reale se vuoi) ---
n = 100;
A = sprandsym(n, 0.05);
% Rendi A definita positiva se usi potenze frazionarie A^t
A = A + (abs(min(eigs(A, 1, 'smallestreal'))) + 1) * speye(n);

k = 5;     % sparsità attesa per riga
t = 0.5;   % potenza in (0, 1)
p = 10;    % numero di elementi

fprintf('=== DEBUG PARAMETRI ===\n');
fprintf('size(A) = [%d, %d], nnz(A) = %d\n', size(A, 1), size(A, 2), nnz(A));
fprintf('k = %d (class: %s)\n', k, class(k));
fprintf('t = %.4f (class: %s)\n', t, class(t));

% --- 2. Simula il calcolo di s e Y come in approx_sparse_mat ---
s_raw = ceil(2 * k * log(n / k));
s = s_raw;
if s <= 4 * k
    s = 4 * k;
end
fprintf('\ns_raw = %d, s finale = %d (rapporto s/k = %.2f)\n', s_raw, s, s / k);

Y = randn(n, s) / sqrt(s);
Y_t = Y.';
fprintf('size(Y)   = [%d, %d]\n', size(Y, 1), size(Y, 2));
fprintf('size(Y_t) = [%d, %d]\n', size(Y_t, 1), size(Y_t, 2));

% --- 3. Test diretto di CoSaMP su un singolo vettore ---
fprintf('\n=== TEST DIRETTO CoSaMP ===\n');
try
    opts = struct('printEvery', inf);
    b_test = randn(s, 1);
    z_test = CoSaMP(Y_t, b_test, k, [], opts);
    fprintf('OK! CoSaMP eseguito senza errori. length(z) = %d, nnz(z) = %d\n', ...
        length(z_test), nnz(z_test));
catch ME
    fprintf('ERRORE in CoSaMP:\n  %s\n', ME.message);
    for idx = 1:length(ME.stack)
        fprintf('  -> %s (riga %d)\n', ME.stack(idx).name, ME.stack(idx).line);
    end
end

% --- 4. Test della pipeline completa p_max_spamram ---
fprintf('\n=== TEST p_max_spamram ===\n');
try
    p_max = p_max_spamram(A, k, t, p);
    fprintf('OK! p_max = %.4e\n', p_max);
catch ME
    fprintf('ERRORE in p_max_spamram:\n  %s\n', ME.message);
    for idx = 1:length(ME.stack)
        fprintf('  -> %s (riga %d)\n', ME.stack(idx).name, ME.stack(idx).line);
    end
end
