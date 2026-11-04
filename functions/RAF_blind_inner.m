function [DD, A, dt_dual, iter,Z] = RAF_blind_inner(D, J, MSI, par, rafpara)

subspaceDim = rafpara.subspaceDim;      L2=0;
alpha = 5e-3;   mu=2e-3;    mul=1e-3;   
tao=rafpara.tao;      theta=8;    m=5; n=2;  size_B=9;

sf = par.sf;  L = size(D,2); s0=1;
[nr, nc,l] = size(MSI);  e = ones(l,nr*nc);
M = nr; N=nc;  sz=[M,N];
MSI3 = Unfold(MSI,size(MSI),3);
[Subspace,~] = svds(D', subspaceDim+L2);  
Dl = Subspace( :, 1:subspaceDim);  
De = Subspace( :, subspaceDim+1:subspaceDim+L2);

E = zeros(L2,nr*nc); 

R=ones(size(MSI,3),size(D,2));
% R=par.R;
rng(10,'twister')
B=  abs(randn(size_B,size_B));

% B = par.psf;
HSI_ini = hyperConvert3D(D', nr/sf, nc/sf); 
FBm = psf2otf(B,sz);
paraa.H          =    @(z)H_z(z, FBm, sf, sz,s0 );
HR_load1 = imresize(HSI_ini, sf,'bicubic'); % 初始点
FBmC = conj(FBm); FBCs=repmat(FBmC,[1 1 L]);
V2 = Dl'*hyperConvert2D(HR_load1); A = V2;
n_dr=nr/sf; n_dc=nc/sf;  O=zeros(size(V2));

dt_dual = cell(1,L) ;
dt_dual_matrix = zeros(nr*nc/(sf^2), L) ;

iter = 0;

FBs1  = repmat(FBm,[1 1 subspaceDim]);
FBCs1=repmat(FBmC,[1 1 subspaceDim]);

for k = 1:m
    iter = iter + 1;

    HSI3 = (D+dt_dual_matrix)';
    HSI = hyperConvert3D(HSI3, nr/sf, nc/sf); 
    HSI_int=zeros(nr,nc,L);
    MM = paraa.H(De*E); RDe = R*De; 
    HSI_int(1:sf:end,1:sf:end,:)=HSI-hyperConvert3D(MM,n_dr, n_dc ); % 初始点
    HHH=ifft2((fft2(HSI_int).*FBCs));
    HSI_BS1=hyperConvert2D(HHH);  % 即HSI_BS
    
    RDl=R*Dl; DTD=Dl'*Dl; 
    CCC=DTD\(tao*RDl'*(e.*MSI3-RDe*E)+Dl'*HSI_BS1); % （26）的第一项＋第三项
    C1=DTD\(tao*(RDl'*RDl)+0.5*(mul+mu)*eye(size(Dl,2)));  % H1
    [Q,Lambda]=eig(C1);
    Lambda=reshape(diag(Lambda),[1 1 subspaceDim]);
    InvLbd=1./repmat(Lambda,[ sf*n_dr  sf*n_dc 1]);
    B2Sum=PPlus(abs(FBs1).^2./( sf^2),n_dr,n_dc);
    InvDI=1./(B2Sum(1:n_dr,1:n_dc,:)+repmat(Lambda,[n_dr n_dc 1]));
    
    for i=1:n
        HR_HSI3=0.5*(mul*V2+mu*A+O); % （26）的第二项
        C3=CCC+DTD\HR_HSI3;
        C30=fft2(reshape((Q\C3)',[nr nc subspaceDim   ])).*InvLbd;
        temp  = PPlus_s(C30/( sf^2).*FBs1,n_dr,n_dc);
        invQUF = C30-repmat(temp.*InvDI,[ sf  sf 1]).*FBCs1; 
        VXF    = Q*reshape(invQUF,[nr*nc subspaceDim])';
        A = reshape(real(ifft2(reshape(VXF',[nr nc subspaceDim ]))),[nr*nc subspaceDim])'; 
        
        B2=A-O/(mul);
        V2= MCP_prox_tnn(B2,alpha/mul,theta,1);
        O=O+mul*(V2-A);
    end
    
    AA = Dl*A;
    MN = paraa.H(AA);
    temp_T = D - MN';
    for i = 1 : L
        dt_dual{i} =  - J{i}'*temp_T(:,i) ; % delta_tau
        %dt_dual_matrix(:, i) = J{i}*dt_dual{i} ;
    end
    dt_dual_matrix = - temp_T;
    
%     e = (R*AA)./MSI3;
%     R= e.*MSI3/AA;
%     R = Column_unitization(R);

    FBm = psf2otf(B,sz);
    FBmC = conj(FBm); FBCs=repmat(FBmC,[1 1 L]);
    FBs1  = repmat(FBm,[1 1 subspaceDim]);
    FBCs1=repmat(FBmC,[1 1 subspaceDim]);
    paraa.H          =    @(z)H_z(z, FBm, sf, sz,s0 );
    
    MSI_BS= Gaussian_downsample(MSI, FBm, sf,s0);
    MSI_BS=hyperConvert2D(MSI_BS);
    R=R_update2(MSI_BS,HSI3,R);
    R = Column_unitization(R);
 
    R_HSI=R*HSI3;
    R_HSI=hyperConvert3D(R_HSI,M/sf,N/sf);
    R_HSI_up=zeros(M,N,l);
    R_HSI_up(s0:sf:end,s0:sf:end,:)=R_HSI;
    B=B_update(R_HSI_up, MSI,size_B,sf,B);
    
    
end

%%
Z=hyperConvert3D(Dl*A,nr, nc );
[PSNR,RMSE,ERGAS,SAM, ~,SSIM,~,~] = quality_assessment(double(im2uint8(par.true_image)),double(im2uint8(Z)),0,1/sf);
fprintf('PSNR=%0.3f,SSIM=%0.3f, ERGAS=%0.3f, SAM=%0.3f, RMSE=%0.3f  \n',PSNR,SSIM,ERGAS,SAM,RMSE);

DD = D+dt_dual_matrix;
unregisHsi = par.unregisHsi;
MN_3D=hyperConvert3D(DD', nr/sf, nc/sf );

subplot(221);   imshow(func_hyperImshow(unregisHsi,[30,60,90]));   title('Initial LR-HSI')
subplot(222);   imshow(func_hyperImshow(MSI,[1,2,3]));   title('Initial MSI')
subplot(223);   imshow(func_hyperImshow(MN_3D,[30,60,90]));         title('Registrated LR-HSI')
subplot(224);   imshow(func_hyperImshow(Z,[30,60,90]));             title('Fused HR-HSI')
% imshow(func_hyperImshow(MN_3D,[10,20,30]),'border','tight');

save(['.\results\','Registered_HSI.mat'],'MN_3D');
save(['.\results\','esB' ], 'B')
save(['.\results\','esR' ], 'R')

