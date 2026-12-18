function B_hat = SpaMRAM(mvp, Y, k, CS)
    arguments
        mvp     % prodotto matrice vettore
        Y       % sensing operator per compressed sensing
        k       % sparsita'
        CS = [] % algoritmo compressed sensing 
    end

    if isempty(CS)
        opts = struct('printEvery', inf);
        CS   = @(Y, b, k) CoSaMP(Y, b, k, [], opts);
    end
    
    n     = size(Y, 1);
    s     = size(Y, 2);
    F_s   = mvp(Y);

    % indici elementi non nulli
    I = zeros(n * s, 1);    % riga
    J = zeros(n * s, 1);    % colonna
    V = zeros(n * s, 1);    % valore
    idx = 0;

    Y_t = Y.';
    for i = 1 : n
        B_y_i = F_s(i,:).';
        row_i = CS(Y_t, B_y_i ,k).';   % B_hat_row = min z : B_y_i = Y^T * z

        [~, j, v] = find(row_i); % estrae solo indici e valori non nulli
        m = length(v);

        I(idx+1 : idx+m) = i;
        J(idx+1 : idx+m) = j;
        V(idx+1 : idx+m) = v;
        idx = idx + m;
    end

    B_hat = sparse(I(1:idx), J(1:idx), V(1:idx), n, n);
end
