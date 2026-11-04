function Se = sparse_func(Y,A,P1,P2,P3,mu)
    [W,H,S] = size(A);  len = W*H*S;
    aa = ttm(ttm(ttm(tensor(Y),P1',1),P2',2),P3',3);
    Dt_y = reshape(aa,[len,1]);
    
    [Q1,sigma1] = eig(P1'*P1);  sigma1 = diag(sigma1); 
    [Q2,sigma2] = eig(P2'*P2);  sigma2 = diag(sigma2);
    [Q3,sigma3] = eig(P3'*P3);  sigma3 = diag(sigma3);

    a = reshape(A,[len,1]);
    NN = reshape(Dt_y+mu*a,[W,H,S]);
    N = ttm(ttm(ttm(tensor(NN),Q1',1),Q2',2),Q3',3);
    n = reshape(N,[len,1]);
    
    S21 = zeros(W*H,1);
    for i = 1:H
        S21((i-1)*W+1:i*W)=sigma2(i)*sigma1;
    end
    S321 = zeros(len,1);
    for i = 1:S
        S321((i-1)*W*H+1:i*W*H)=sigma3(i)*S21;
    end
    
    m = n./(S321+mu);
    M = reshape(m,[W,H,S]);
    Se = double(ttm(ttm(ttm(tensor(M),Q1,1),Q2,2),Q3,3));




