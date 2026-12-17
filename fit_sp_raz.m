for a = 1:k_max       
% Get the poles
nn = 1000;
AA = sparse(diag(logspace(log10(lb), log10(ub), nn)));
FF = sparse(diag(diag(AA).^t));
bb = ones(nn, 1);

xi  = 0.0001 * ones(1, k_max); inf(1, k_max);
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
fAv = A * (V(:, 1:end) * f1(Am)) * normv;
res_rkfit(1) = norm(fAv-exact)/norm(exact);

normv = sqrt(v' * A * v);
for k = 2 : length(xi)
  [V, K, H] = rat_krylov(B, A, V, K, H, xi(k),...
  struct('inner_product', @(x,y)(x' * A * y)));
  Am = V(:, 1:end)' * B * V(:, 1:end);
  fAv = A * (V(:, 1:end) * f1(Am)) * normv;
  res_rkfit(k) = norm(fAv-exact) / norm(exact);
end
end


% Need t, A, B

for a = 1:30


    if a == 1
        k_max = 40;
        % parameters
        delta = 5;
        tol = eps();
       
        % compute reference solution
        f = @(x)(x.^t);
        f1 = @(A)(g1(A, f, 0));
        [exact, ~ , ~] = gen_rat_adapt_y(A, A, B, A, v, f1,...
            delta, eps(), k_max*2, 0);

        % Bounds for the spectrum
        opts.tol = 1d-1;
        lb = eigs(B, A, 1, 'sm', opts);
        ub = eigs(B, A, 1, 'lm', opts);
   end

   k_max = a;
  
   % Get the poles
   nn = 1000;
   AA = sparse(diag(logspace(log10(lb), log10(ub), nn)));
   FF = sparse(diag(diag(AA).^t));
   bb = ones(nn, 1);
   
   xi  = 0.0001 * ones(1, k_max); inf(1, k_max);
   [xi, ratfun, misfit, out] = ...
     rkfit(FF, AA, bb, xi, ...
           struct('real', 1, 'reduction', 1, 'maxit', 15, ...
                  'stable', 1, 'tol', 1d-13));
   
   % Compute RAD
   [V, K, H] = rat_krylov(B, A, v, xi(1),...
       struct('inner_product', @(x,y)(x' * A * y)));
   normv = sqrt(v' * A * v);
   
   % Compute approximations
   res_rkfit = zeros(length(xi),1);
   Am = V(:, 1:end)' * B * V(:, 1:end);
   fAv = A * (V(:, 1:end) * f1(Am)) * normv;
   res_rkfit(1) = norm(fAv-exact)/norm(exact);
   
   normv = sqrt(v' * A * v);
   for k = 2 : length(xi)
     [V, K, H] = rat_krylov(B, A, V, K, H, xi(k),...
     struct('inner_product', @(x,y)(x' * A * y)));
     Am = V(:, 1:end)' * B * V(:, 1:end);
     fAv = A * (V(:, 1:end) * f1(Am)) * normv;
     res_rkfit(k) = norm(fAv-exact) / norm(exact);
   end

   res_rkfitB(a) = res_rkfit(length(xi));
end