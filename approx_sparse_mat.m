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
