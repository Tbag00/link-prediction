function [gamma, i, j, it] = alg52(A, p, alpha, itmax)
% Stima i p elementi di modulo massimo della matrice A (Algoritmo 5.2)
% con mascheramento (deflation) delle entrate già trovate.

[m, n] = size(A);
gamma = zeros(p, 1); i = zeros(p, 1); j = zeros(p, 1);
t = ceil(alpha * p);

% Costruisce le prime due colonne dense e t-2 versori casuali distinti
col1 = ones(n, 1) / n; idx = (1:n)';
b = ((-1).^(idx + 1)) .* (1 + (idx - 1) / (n - 1));
col2 = (2 / (3 * n)) * b;
if t == 1, X = col1; prev_ind = [];
elseif t == 2, X = [col1, col2]; prev_ind = [];
else, prev_ind = randperm(n, t - 2)';
    X = [col1, col2, sparse(prev_ind, (1:(t - 2))', 1, n, t - 2)];
end

% Mappa la colonna locale di X/Y nell'indice di colonna reale in A
% e memorizza i valori con segno delle entrate mascherate
x_row_idx = zeros(t, 1);
vals = zeros(p, 1);

for it = 1:itmax
    Y = A * X;
    if it > 1
        % Maschera in Y i contributi delle entrate già salvate in (i, j)
        M = sparse(i(i > 0), j(i > 0), vals(i > 0), m, n);
        Y = Y - M * X;
    end
    [ynorms, indy, colnum] = argmax(Y, t);
    if it == 1 && t > 2
        % Prima iterazione: inizializza la top-p solo dalle colonne reali Y(:, 3:t)
        [gamma, i, j_local] = argmax(Y(:, 3:t), p);
        j = prev_ind(j_local);
        vals = full(A(sub2ind([m, n], i, j)));
    elseif it > 1
        % Iterazioni successive: fonde i nuovi candidati reali con la top-p corrente
        [gamma, i, j, improved] = update_top_p(gamma, i, j, ynorms, indy, x_row_idx(colnum), p);
        if ~improved, break; end
        vals = full(A(sub2ind([m, n], i, j)));
    end

    % Estrae le t righe più promettenti di A e maschera le entrate già trovate
    W = sparse(indy, (1:t)', 1, m, t);
    M = sparse(i(i > 0), j(i > 0), vals(i > 0), m, n);
    Z = A' * W - M' * W;
    [znorms, indz, ~] = argmax(Z, t);
    if it > 1
        % Criteri di arresto: nessun miglioramento oppure colonne già visitate
        if all(znorms <= ynorms) || all(ismember(indz, prev_ind)), break; end
        % Sostituisce gli indici già in prev_ind con nuovi indici casuali inediti
        for k = 1:t
            if ismember(indz(k), prev_ind)
                avail = setdiff(1:n, union(indz, prev_ind));
                if ~isempty(avail)
                    indz(k) = avail(randi(numel(avail)));
                end
            end
        end
        prev_ind = union(prev_ind, indz);
    end
    % Aggiorna la mappa e prepara i t versori puri per il giro successivo
    x_row_idx = indz;
    X = sparse(indz, (1:t)', 1, n, t);
end
end

function [gamma, i, j, improved] = update_top_p(gamma, i, j, ynorms, indy, j_cand, p)
% Aggiorna la top-p unendo ai valori correnti i soli candidati nuovi e distinti.
% Deduplica le coppie (indy, j_cand) dentro il batch, scarta quelle già in [i, j]
% e imposta improved = true se almeno un candidato supera la soglia gamma(p).
[cand_ij, uniq_idx] = unique([indy, j_cand], 'rows', 'stable');
idx_new = uniq_idx(~ismember(cand_ij, [i, j], 'rows'));
improved = any(ynorms(idx_new) > gamma(p));
if improved
    [gamma, ord] = maxk([gamma; ynorms(idx_new)], p);
    all_i = [i; indy(idx_new)];
    all_j = [j; j_cand(idx_new)];
    i = all_i(ord); j = all_j(ord);
end
end

function [vals, row_idx, col_idx] = argmax(M, k)
% Estrae i k valori di modulo massimo da M in ordine decrescente
% e riconverte gli indici lineari in coordinate (riga, colonna).
[vals, lin_idx] = maxk(abs(M(:)), k);
[row_idx, col_idx] = ind2sub(size(M), lin_idx);
end