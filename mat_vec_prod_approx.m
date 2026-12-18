% t = 0.5;
% n = 1000;
% 
% f = @(X) X^t;
% f1 = @(X) X^t * eye(size(X,1), 1);  % f1(X) = f(X)*e_1
% 
% A = speye(n);
% 
% R = sprand(n, n, 0.01); 
% B = R' * R + speye(n); % per fare test uso spettro reale
% 
% v = randn(n,1);
% exact = f(B)*v;


function [fBv, res_rkfit] = mat_vec_prod_approx(B, v, t, exact)
    arguments
        B
        v
        t = 0.5
        exact = []
    end

    f1 = @(X) X^t * eye(size(X,1), 1);

    opts.tol = 1e-10;
    opts.maxit = 1000;

    lambda_max = eigs(B, 1, 'largestreal', opts);
    lb = 1;
    ub = 1.05 * lambda_max;

    k_max = 15;
    nn = 1000;

    % Get the poles
    AA = sparse(diag(logspace(log10(lb), log10(ub), nn)));
    FF = sparse(diag(diag(AA).^t));
    bb = ones(nn, 1);

    xi = 0.0001 * ones(1, k_max);
    xi = rkfit(FF, AA, bb, xi, ...
               struct('real', 1, 'reduction', 1, 'maxit', 15, ...
                      'stable', 1, 'tol', 1e-12));

    % Compute RAD
    normv = norm(v);
    V = rat_krylov(B, v, xi);

    % Compute approximation
    Bm = V' * B * V;
    fBv = V * f1(Bm) * normv;

    if ~isempty(exact)
        res_rkfit = norm(fBv - exact) / norm(exact);
    else
        res_rkfit = [];
    end
end

% fprintf('\n--- RISULTATI ---\n');
% fprintf('Intervallo spettrale: [%.6e, %.6e]\n', lb, ub);
% fprintf('Norma soluzione esatta: %.6e\n', norm(exact));
% fprintf('Errore relativo finale: %.6e\n', res_rkfit(end));
