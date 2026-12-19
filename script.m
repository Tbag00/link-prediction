% test per algoritmo 5.1
rng(67);
n        = 1000;
p        = 5;
alpha    = 10;      % con alpha = 10 e p = 5 avresti t = n = 50
itmax    = 20;
n_trials = 1;
exp_t    = 0.5;    % stesso esponente usato in alg51

h51 = 0; psi51 = 0; it51_tot = 0;
e   = ones(n, 1);

for s = 1:n_trials
    d = 3 + 3 * rand(n, 1);
    A = spdiags([-e, d, -e], -1:1, n, n);

    % Ground truth esatta su f(A) = A^0.5
    fA_exact = full(A)^exp_t;
    [gex, idx] = maxk(abs(fA_exact(:)), p);
    [iex, jex] = ind2sub([n, n], idx);

    % Stima tramite Algoritmo 5.1 con mat_mat_prod_approx
    [g51, i51, j51, it51] = alg51(A, p, alpha, itmax, 0.5, true);   % elemento, riga, colonna, iterazioni

    h51      = h51 + sum(ismember([i51, j51], [iex, jex], 'rows'));
    psi51    = psi51 + mean(g51 ./ gex);
    it51_tot = it51_tot + it51;
end

fprintf('5.1 (f(A) = A^%.1f) -> hit: %.2f/%d | Psi: %.3f | it: %.2f\n', ...
    exp_t, h51/n_trials, p, psi51/n_trials, it51_tot/n_trials);
