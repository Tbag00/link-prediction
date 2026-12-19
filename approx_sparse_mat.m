% approssima matrice sparsa e funzione di matrice utilizzando SpaMRAM
function [B_hat, re] = approx_sparse_mat(A, k, t, CS, f_exact)
    arguments
        A              % matrice a cui applicare la funzione
        k              % densità / sparsità attesa per riga
        t = 1          % potenza eventuale della matrice
        CS = []        % algoritmo per compressed sensing
        f_exact = []   % opzionale: matrice esatta
    end

    if t == 1
        mvp = @(X) A * X;
    else
        mvp = @(X) mat_mat_prod_approx(A, X, t);
    end
    if isempty(CS)
        opts = struct('printEvery', inf, 'maxiter', 50);
        CS   = @(Y, b, k) CoSaMP(Y, b, k, [], opts);
    end

    n = size(A, 1);
    s = ceil(2 * k * log(n / k));  % numero di misurazioni per compressed sensing
                                   % il paper richiede O(k * log n) 

    % CoSaMP richiede s > 3*k misurazioni, il paper di SpaMRAM inoltre 
    % dichiara che s = O(k) funziona empiricamente
    if s <= 4*k
        s = 4*k;
    end

    Y = randn(n, s) / sqrt(s);  % matrice rumore gaussiano di varianza 1/s

    B_hat = SpaMRAM(mvp, Y, k, CS);

    % Confronto opzionale con f(A) esatta (solo se richiesto il 2° output)
    if nargout > 1
        if isempty(f_exact)
            B_exact = A^t;
        elseif isa(f_exact, 'function_handle')
            B_exact = f_exact(A);
        else
            B_exact = f_exact;
        end
        
        re = norm(B_hat - B_exact, 'fro') / norm(B_exact, 'fro');
    end
end
