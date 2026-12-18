%% main.m - Test di approx_sparse_mat e SpaMRAM
clear; clc; rng(42);

% --- Parametri della simulazione ---
n        = 200;              % dimensione della matrice (n x n)
k_vals   = 5:5:25;           % valori di sparsita' k da testare (4*k < n)
num_runs = 10;               % numero di run per calcolare la media
mean_rel = zeros(size(k_vals));

for idx = 1:numel(k_vals)
    k = k_vals(idx);
    v_rel = zeros(1, num_runs);

    for q = 1:num_runs
        % Matrice di test sparsa con ~k elementi dominanti per riga + piccolo rumore
        A_true = full(sprandn(n, n, k / n)) + 1e-4 * randn(n, n);

        % Chiamata alla tua funzione (f = [] -> approssima A_true, CS = [] -> CoSaMP)
        B_hat = approx_sparse_mat(k, A_true, [], []);

        % Errore relativo in norma 2
        v_rel(q) = norm(A_true - B_hat, 2) / norm(A_true, 2);
    end

    mean_rel(idx) = mean(v_rel);
    fprintf('k = %2d | Errore relativo medio (norma 2): %.3e\n', k, mean_rel(idx));
end

% --- Grafico dell'errore relativo medio al variare di k ---
figure;
semilogy(k_vals, mean_rel, '-o', 'LineWidth', 1.5);
xlabel('Sparsita'' k');
ylabel('Errore relativo medio ||A - B_{hat}||_2 / ||A||_2');
title('Approssimazione di matrice sparsa con SpaMRAM + CoSaMP');
grid on;


%% ========================================================================
%  LE TUE FUNZIONI
%  ========================================================================

function B_hat = approx_sparse_mat(k, A, f, CS)
    if nargin < 3
        f = [];
    end
    if nargin < 4
        CS = [];
    end

    if ~isempty(f)
        %% codice di Krylov
        mvp = @(X) A * X;
    else
        mvp = @(X) A * X;
    end
    if isempty(CS)
        opts = struct('printEvery', inf);
        CS   = @(Y, b, k) CoSaMP(Y, b, k, [], opts);
    end

    n = size(A, 1);

    s = ceil(2*k*log(n/k));  % numero di misurazioni

    % CoSaMP funziona solo con s > 4k
    % inoltre il paper sugerisce che a livello pratico
    % s = O(k) funzionano bene quindi usiamo s = 4k
    if s <= 3*k
        s = 4*k;
    end

    Y = randn(n, s) / sqrt(s);  % matrice rumore gaussiano di varianza 1/s come da paper

    B_hat = SpaMRAM(mvp, Y, k, CS);
end


function B_hat = SpaMRAM(mvp, Y, k, CS)
    % mvp: prodotto matrice vettore
    % k:   sparsita'
    % Y:   sensing operator per compressed sensing
    % CS:  algoritmo compressed sensing (eventualmente lo metteremo a scelta)

    if nargin < 4 || isempty(CS)
        opts = struct('printEvery', inf);
        CS   = @(Y, b, k) CoSaMP(Y, b, k, [], opts);
    end
    
    n     = size(Y, 1);
    F_s   = mvp(Y);
    B_hat = zeros(n, n);

    Y_t = Y.';
    for i = 1 : n
        B_y_i      = F_s(i,:).';
        B_hat(i,:) = CS(Y_t, B_y_i ,k).';   % B_hat_row = min z : B_y_i = Y^T * z
    end
end