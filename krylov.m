rng(67);
N     = 1000;                      % taglia comoda per verificare l'errore
%A     = gallery('tridiag', N);
A = sprand(N, N, 5/N);
b     = eye(N, 1);
alpha = 0.5;

F = @(M) M.^(alpha);

xi_init = inf(1, 10);              % prova anche -logspace(-2, 1, 8)
[xi, ratfun, misfit, out] = rkfit(F, A, b, xi_init, 'real');

prod_approx = ratfun(A, b);
prod_ref    = (A^alpha) * b;

fprintf('Errore assoluto : %.3e\n', norm(prod_ref - prod_approx));
fprintf('Errore relativo : %.3e\n', norm(prod_ref - prod_approx) / norm(prod_ref));