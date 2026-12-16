%% main.m - Test e debug di approx_sparse_mat e SpaMRAM
clear; clc; rng(42);

% --- Parametri del test ---
n        = 200;                 % dimensione della matrice (n x n)
k_vals   = 5:5:25;              % valori di sparsita' da testare (con 4*k < n)
num_runs = 10;                  % ripetizioni per mediare la casualita' di Y e A
mean_rel = zeros(size(k_vals));

fprintf('Avvio test su matrice sparsa %dx%d...\n', n, n);

for idx = 1:numel(k_vals)
    k = k_vals(idx);
    v_rel = zeros(1, num_runs);

    for q = 1:num_runs
        % Costruisco una matrice sparsa di test con circa k voci grandi per riga
        % + piccolo rumore fuori supporto
        A_true = full(sprandn(n, n, k / n)) + 1e-4 * randn(n, n);

        % Test con f = [] (recupero diretto della matrice sparsa A_true)
        B_hat = approx_sparse_mat(k, A_true, [], []);

        % Errore relativo in norma spettrale (norma 2)
        v_rel(q) = norm(A_true - B_hat, 2) / norm(A_true, 2);
    end

    mean_rel(idx) = mean(v_rel);
    fprintf('k = %2d | Errore relativo medio (norma 2): %.3e\n', k, mean_rel(idx));
end

% --- Grafico dei risultati ---
figure;
semilogy(k_vals, mean_rel, '-o', 'LineWidth', 1.5);
xlabel('Sparsita'' k');
ylabel('Errore relativo medio ||A - B_{hat}||_2 / ||A||_2');
title('Test SpaMRAM (Algoritmo 1) con CoSaMP');
grid on;


%% ========================================================================
%  FUNZIONI LOCALI
%  ========================================================================

function B_hat = approx_sparse_mat(k, A, f, CS)
% APPROX_SPARSE_MAT Approssima A oppure f(A) tramite SpaMRAM (Algoritmo 1).
%
% Input:
%   k  - numero massimo di elementi dominanti da recuperare per riga
%   A  - matrice quadrata (n x n)
%   f  - (opzionale) function handle per f(A), es. @expm; [] per recuperare A
%   CS - (opzionale) solver compressed sensing @(Phi, b, k); [] per CoSaMP

    if nargin < 3, f = [];  end
    if nargin < 4, CS = []; end

    if ~isempty(f)
        %% Codice di Krylov (placeholder: per test su matrici piccole usiamo f(A)*X)
        mvp = @(X) f(A) * X;
    else
        mvp = @(X) A * X;
    end

    if isempty(CS)
        opts = struct('printEvery', inf);
        CS   = @(Phi, b, k_sp) CoSaMP(Phi, b, k_sp, [], opts);
    end

    n = size(A, 1);

    % Numero di misurazioni raccomandato teoricamente: s = ceil(2*k*log(n/k))
    s = ceil(2 * k * log(n / k));

    % CoSaMP richiede k < s/3 (quindi s > 3*k); usiamo s = 4*k se s <= 3*k
    if s <= 3 * k
        s = 4 * k;
    end
    s = min(s, n); % evita di superare la dimensione n della matrice

    Y = randn(n, s) / sqrt(s);  % matrice gaussiana di varianza 1/s come da paper

    B_hat = SpaMRAM(mvp, Y, k, CS);
end


function B_hat = SpaMRAM(mvp, Y, k, CS)
% SPAMRAM Sparse Matrix Recovery Algorithm using Matvecs (Algoritmo 1).

    if nargin < 4 || isempty(CS)
        opts = struct('printEvery', inf);
        CS   = @(Phi, b, k_sp) CoSaMP(Phi, b, k_sp, [], opts);
    end

    n     = size(Y, 1);
    F_s   = mvp(Y);
    B_hat = zeros(n, n);

    Phi = Y.';
    for i = 1:n
        B_y_i      = F_s(i, :).';
        B_hat(i, :) = CS(Phi, B_y_i, k).';   % B_hat_row = min z : B_y_i = Y^T * z
    end
end


function [x, r, normR, residHist, errHist] = CoSaMP(A, b, k, errFcn, opts)
% Implementazione compatibile con CoSaMP di Stephen Becker (2011/2012)
% per rendere main.m eseguibile anche stand-alone.

    if nargin < 4, errFcn = []; end
    if nargin < 5 || isempty(opts), opts = struct(); end

    printEvery  = get_opt(opts, 'printEvery', 1000);
    maxiter     = get_opt(opts, 'maxiter', 100);
    normTol     = get_opt(opts, 'normTol', 1e-10);
    addK        = round(get_opt(opts, 'addK', 2 * k));
    support_tol = get_opt(opts, 'support_tol', 1e-10);

    Af = @(z) A * z;
    At = @(z) A' * z;

    r     = b;
    Ar    = At(r);
    N     = size(Ar, 1);
    M     = size(r, 1);

    if k > M / 3
        error('k cannot be larger than M/3 (k=%d, s=%d)', k, M);
    end

    x         = zeros(N, 1);
    ind_k     = [];
    residHist = zeros(maxiter, 1);
    errHist   = zeros(maxiter, 1);

    for kk = 1:maxiter
        y_sort  = sort(abs(Ar), 'descend');
        cutoff  = max(y_sort(min(addK, N)), support_tol);
        ind_new = find(abs(Ar) >= cutoff);

        T   = union(ind_new, ind_k);
        x_T = A(:, T) \ b;

        cutoff_k = find_cutoff(x_T, k);
        Tk       = find(abs(x_T) >= cutoff_k);
        if numel(Tk) > k
            [~, ord] = sort(abs(x_T(Tk)), 'descend');
            Tk = Tk(ord(1:k));
        end

        ind_k      = T(Tk);
        x          = zeros(N, 1);
        x(ind_k)   = x_T(Tk);

        r_old = r;
        r     = b - A(:, ind_k) * x_T(Tk);
        normR = norm(r);

        if ~isempty(errFcn)
            errHist(kk) = errFcn(x);
        end
        residHist(kk) = normR;

        if ~mod(kk, printEvery)
            fprintf('Iter %d: resid = %.2e\n', kk, normR);
        end

        if normR < normTol || norm(r - r_old) < normTol
            residHist = residHist(1:kk);
            errHist   = errHist(1:kk);
            break;
        end

        Ar = At(r);
    end
end

function val = get_opt(s, field, default)
    if isfield(s, field) && ~isempty(s.(field))
        val = s.(field);
    else
        val = default;
    end
end

function tau = find_cutoff(x, k)
    xs = sort(abs(x), 'descend');
    if k > length(xs)
        tau = xs(end) * 0.999;
    else
        tau = xs(k);
    end
end
