function [gamma, i, j, it] = alg41(A, t, itmax)
[m, n] = size(A); gamma = 0; i = 1; j = 1;
col1 = ones(n, 1) / n; idx = (1:n)';
b = ((-1).^(idx + 1)) .* (1 + (idx - 1) / (n - 1));
col2 = (2 / (3 * n)) * b;
if t == 1, X = col1; prev_ind = [];
elseif t == 2, X = [col1, col2]; prev_ind = [];
else, prev_ind = randperm(n, t - 2);
    X = [col1, col2, sparse(prev_ind, 1:(t - 2), 1, n, t - 2)];
end
x_row_idx = zeros(1, t);
for it = 1:itmax
    Y = A * X; [mu, indy] = max(abs(Y), [], 1); [y_max, col_idx] = max(mu);
    if it == 1 && t > 2, [gamma, k_sub] = max(mu(3:t)); i = indy(2 + k_sub); j = prev_ind(k_sub);
    elseif it > 1, if y_max > gamma, gamma = y_max; i = indy(col_idx); j = x_row_idx(col_idx); else, break; end; end
    W = sparse(indy, 1:t, 1, m, t); Z = A' * W; [psi, indz] = max(abs(Z), [], 1); z_max = max(psi);
    if it > 1
        if z_max <= y_max || all(ismember(indz, prev_ind)), break; end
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
    x_row_idx = indz;
    X = sparse(indz, 1:t, 1, n, t);
end
end