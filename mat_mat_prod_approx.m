function [fBv, res_rkfit] = mat_mat_prod_approx(B, v, t, exact)
    arguments
        B
        v
        t = 0.5
        exact = []
    end

    f1 = @(X) X^t * eye(size(X,1), 1);

    opts.tol = 1e-3;
    opts.maxit = 1000;

    lambda_max = eigs(B, 1, 'largestreal', opts);
    lambda_min = eigs(B, 1, 'smallestreal', opts);
    lb = 0.95 * lambda_min;
    ub = 1.05 * lambda_max;

    k_max = 15; % numero massimo poli
    nn = 1000;

    % Poli calcolati UNA volta sola per tutte le colonne
    AA = sparse(diag(logspace(log10(lb), log10(ub), nn)));
    FF = sparse(diag(diag(AA).^t));
    bb = ones(nn, 1);

    xi = 0.0001 * ones(1, k_max);   % poli iniziali
    xi = rkfit(FF, AA, bb, xi, ...
        struct('real', 1, 'reduction', 1, 'maxit', 15, ...
        'stable', 1, 'tol', 1e-12));

    % Ciclo sulle colonne di v
    s = size(v, 2);
    fBv = zeros(size(B, 1), s);

    for j = 1:s
        vj = full(v(:, j));
        normvj = norm(vj);
        V = rat_krylov(B, vj, xi);  % base ortonormale di Krylov
        Bm = V' * B * V;    % approssimazione di B
        fBv(:, j) = V * f1(Bm) * normvj;
    end

    if ~isempty(exact)
        res_rkfit = norm(fBv - exact, 'fro') / norm(exact, 'fro');
    else
        res_rkfit = [];
    end
end
