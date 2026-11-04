function  [Z,R, kappa] =  BRF_FusG( HSI, MSI,R,sf,brf,par,outer,inner)
hwaitbar = waitbar(0,'BRF model is running...');

alpha = brf.alpha;
beta  = brf.beta;
mu1 = brf.mu1;
mu2 = brf.mu2;
tao = brf.tao;
L1 = brf.p; L=size(HSI,3);

HSI3=Unfold(HSI,size(HSI),3);   
MSI3=Unfold(MSI,size(MSI),3);  
[Dic,~] = svds(HSI3,L1);  

[nr, nc,~] = size(MSI); 

hr_load1=imresize(HSI, sf,'bicubic'); % 初始点

V2   = Dic'*hyperConvert2D(hr_load1); 
A    = V2;  
G    = V2;
n_dr=nr/sf; n_dc=nc/sf;  
O1 = zeros(size(V2));
O2 = zeros(size(V2));

FBm  = par.fft_B;
FBmC = conj(FBm); 
FBCs = repmat(FBmC,[1 1 L]);
FBs1 = repmat(FBm,[1 1 L1]);  
FBCs1 = repmat(FBmC,[1 1 L1]);

if brf.isblind == 1
    R = ones(size(MSI,3),size(HSI,3));
    R = R/size(HSI,3);
    % load('RHSI_CNN.mat');  
    % R  = MSI3/Unfold(RHSI_CNN,size(HSI),3);

    % s0 = par.s0;
    % MSI_down = MSI(s0:sf:end,s0:sf:end,:);
    % MSI_d3 = hyperConvert2D(MSI_down);
    % F = MSI_d3*pinv(HSI3);
    % 
    % for band = 1:size(F,1)
    %     div = sum(F(band,:));
    %     for i = 1:size(F,2)
    %         F(band,i) = F(band,i)/div;
    %     end
    % end
    % R = F;
end

%%
tic
kappa = zeros(1,outer);
for k = 1:outer
    A1 = A;
    fprintf('Iteration: %d  ',k);
    HSI_int=zeros(nr,nc,L);
    HSI_int(1:sf:end,1:sf:end,:) = HSI; % 初始点
    HHH = ifft2((fft2(HSI_int).*FBCs));
    HSI_BS1 = hyperConvert2D(HHH);  % 即HSI_BS
    
    RDic = R*Dic; DTD = Dic'*Dic; 
    CCC = DTD\(tao*RDic'*(MSI3)+Dic'*HSI_BS1); % （26）的第一项＋第三项
    C1  = DTD\(tao*(RDic'*RDic)+0.5*(mu1)*eye(size(Dic,2)));  % H1
    [Q,Lambda] = eig(C1);
    Lambda = reshape(diag(Lambda),[1 1 L1]);
    InvLbd = 1./repmat(Lambda,[ sf*n_dr  sf*n_dc 1]);
    B2Sum  = PPlus(abs(FBs1).^2./( sf^2),n_dr,n_dc);
    InvDI  = 1./(B2Sum(1:n_dr,1:n_dc,:)+repmat(Lambda,[n_dr n_dc 1]));
    
    for i=1:inner
        hr_HSI3 = 0.5*(mu1*V2+O1+mu2*G+O2); % （26）的第二项
        C3   = CCC+DTD\hr_HSI3;
        C30  = fft2(reshape((Q\C3)',[nr nc L1   ])).*InvLbd;
        temp = PPlus_s(C30/( sf^2).*FBs1,n_dr,n_dc);
        invQUF = C30-repmat(temp.*InvDI,[ sf  sf 1]).*FBCs1; 
        VXF    = Q*reshape(invQUF,[nr*nc L1])';
        A = reshape(real(ifft2(reshape(VXF',[nr nc L1 ]))),[nr*nc L1])'; 
        
        B1 = A-O1/mu1;
        V2 = Prox_CapL1(B1',alpha/mu1,brf.v);  % group sparse
        V2 = V2';

        B2 = A-O2/mu2;
        G  = sign(B2).*max(abs(B2)-beta/mu2,0);
        % G = prox_MCP(B2,beta/mu2,5,1);

        O1 = O1+mu1*(V2-A);
        O2 = O2+mu2*(G-A);
    end
    
    ABS = Gaussian_downsample(hyperConvert3D(A, nr, nc ), FBm, sf, par.s0);
    ABS = hyperConvert2D(ABS);
    H   = HSI3*ABS'+R'*MSI3*A';
    Dic = CG( Dic,ABS,R,A,H,100 ,0);
   
    if brf.isblind == 1
        R = R_update2(MSI3,Dic*A,R);
    end
    
    kappa(k) = norm(A1-A)/norm(A);

    Z = hyperConvert3D(Dic*A, nr, nc );
if brf.iscal == 1
    [PSNR,RMSE,ERGAS,SAM, ~,SSIM,~,~] = quality_assessment(double(im2uint8(par.true_image)),double(im2uint8(Z)),0,1/sf);
    fprintf('PSNR=%0.3f, SSIM=%0.3f, ERGAS=%0.3f, SAM=%0.3f, RMSE=%0.3f  \n',PSNR,SSIM,ERGAS,SAM,RMSE);
else
    fprintf('Here we do not calculate psnr. \n');
end
waitbar(k/outer,hwaitbar);
end
close(hwaitbar);
time = toc;
disp([' time consumed by BRF is ' num2str(time) ]);


