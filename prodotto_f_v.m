t = 0.5;
n = 1000;

f = @(X) X^t;
f1 = @(X) X^t * eye(size(X,1), 1);  % f1(X) = f(X)*e_1

A = speye(n);

R = sprand(n, n, 0.01); 
B = R' * R + speye(n); % per fare test uso spettro reale

v = randn(n,1);
exact = f(B)*v;

opts.tol = 1e-10;
opts.maxit = 1000;

lambda_max = eigs(B, 1, 'largestreal', opts);

lb = 1;
ub = 1.05 * lambda_max;

k_max = 12;
nn = 1000;

% Get the poles
AA = sparse(diag(logspace(log10(lb), log10(ub), nn)));
FF = sparse(diag(diag(AA).^t));
bb = ones(nn, 1);

xi  = 0.0001 * ones(1, k_max);
[xi, ratfun, misfit, out] = ...
  rkfit(FF, AA, bb, xi, ...
        struct('real', 1, 'reduction', 1, 'maxit', 15, ...
               'stable', 1, 'tol', 1e-12));

% Compute RAD
[V, K, H] = rat_krylov(B, A, v, xi(1),...
    struct('inner_product', @(x,y)(x' * A * y)));
normv = sqrt(v' * A * v);

% Compute approximations
res_rkfit = zeros(length(xi),1);
Am = V(:, 1:end)' * B * V(:, 1:end);
fBv = A * (V(:, 1:end) * f1(Am)) * normv;
res_rkfit(1) = norm(fBv-exact) / norm(exact);

normv = sqrt(v' * A * v);
% in piu'
for k = 2 : length(xi)
    [V, K, H] = rat_krylov(B, A, V, K, H, xi(k),...
    struct('inner_product', @(x,y)(x' * A * y)));
    Am = V(:, 1:end)' * B * V(:, 1:end);
    fBv = A * (V(:, 1:end) * f1(Am)) * normv;
    res_rkfit(k) = norm(fBv-exact) / norm(exact);

    fprintf('Iterazione %d  | Errore relativo: %.3e\n', ...
        k, res_rkfit(k));
end

fprintf('\n--- RISULTATI ---\n');
fprintf('Intervallo spettrale: [%.6e, %.6e]\n', lb, ub);
fprintf('Norma soluzione esatta: %.6e\n', norm(exact));
fprintf('Errore relativo finale: %.6e\n', res_rkfit(end));
