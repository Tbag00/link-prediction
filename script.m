rng(42);
n = 1000;
p = 5;
alphas = [1.1,1.3,1.5, 2, 4, 6, 8, 10, 15, 20, 50]; % valori di alpha da testare
itmax = 20;
n_trials = 1;
exp_t = 0.5;

n_alpha = numel(alphas);
h51 = zeros(n_alpha, 1);
psi51 = zeros(n_alpha, 1);
it51_tot = zeros(n_alpha, 1);
time_tot = zeros(n_alpha, 1);

e = ones(n, 1);

for s = 1:n_trials
    d = 3 + 3 * rand(n, 1);
    A = spdiags([-e, d, -e], -1:1, n, n);

    % Ground truth esatta calcolata una sola volta per trial
    fA_exact = full(A)^exp_t;
    [gex, idx] = maxk(abs(fA_exact(:)), p);
    [iex, jex] = ind2sub([n, n], idx);

    for a = 1:n_alpha
        alpha = alphas(a);

        tic;
        [g51, i51, j51, it51] = alg51(A, p, alpha, itmax, exp_t, true);
        time_tot(a) = time_tot(a) + toc;

        h51(a) = h51(a) + sum(ismember([i51, j51], [iex, jex], 'rows'));
        psi51(a) = psi51(a) + mean(g51 ./ gex);
        it51_tot(a) = it51_tot(a) + it51;
    end
end

fprintf('5.1 (n=%d, p=%d, f(A)=A^%.1f, trials=%d)\n', n, p, exp_t, n_trials);
for a = 1:n_alpha
    fprintf('alpha = %2d (t = %3d) -> hit: %.2f/%d | Psi: %.3f | it: %.2f | tempo: %.3f s\n', ...
        alphas(a), ceil(alphas(a) * p), ...
        h51(a)/n_trials, p, ...
        psi51(a)/n_trials, ...
        it51_tot(a)/n_trials, ...
        time_tot(a)/n_trials);
end