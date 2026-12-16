function B_hat = SpaMRAM(mvp, Y, k, CS)
    % mvp: prodotto matrice vettore
    % k:   sparsita'
    % Y:   sensing operator per compressed sensing
    % CS:  algoritmo compressed sensing (eventualmente lo metteremo a scelta

    if nargin < 4 || isempty(CS)
        opts = struct('printEvery', inf);
        CS   = @(Y, b, k) CoSaMP(Y, b, k, [], opts);
    end
    
    n     = size(Y, 1);
    F_s   = mvp(Y);
    B_hat = zeros(n, n);

    Phi = Y.';
    for i = 1 : n
        B_y_i      = F_s(i,:).';
        B_hat(i,:) = CS(Phi, B_y_i ,k).';   % B_hat_row = min z : B_y_i = Y^T * z
    end
end
