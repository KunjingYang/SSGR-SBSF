clear
load('.\data\R.mat');
addpath('RAF_NLRGS_toolbox','data')
addpath('tensor_toolbox_2.6','BRF_toolbox')


true_image   =   load('.\data\superballs.mat');
true_image   =   true_image.S ;
true_image   =   double(true_image); 
true_image   =   true_image/max(true_image(:));
par.true_image = true_image ;
[M,N,L]      =   size(true_image);

sf = 8;  s0 = 1;  sz = [M N];   par.s0 = s0;
psf            =    fspecial('gaussian',7,2);
par.fft_B      =    psf2otf(psf,sz);
par.fft_BT     =    conj(par.fft_B);
par.H          =    @(z)H_z(z, par.fft_B, sf, sz,s0 );
par.HT         =    @(y)HT_y(y, par.fft_BT, sf, sz,s0);

F = create_F();
 for band = 1:size(F,1)
        div = sum(F(band,:));
        for i = 1:size(F,2)
            F(band,i) = F(band,i)/div;
        end
 end
 
S_bar = hyperConvert2D(true_image );
hyper= par.H(S_bar); % Ä£ºý+½µ²ÉÑù ¼´BS
MSI = hyperConvert3D((F*S_bar), M, N);
HSI =hyperConvert3D(hyper,M/sf, N/sf );

%% noise

SNRh=40;
hyper= par.H(S_bar);
sigmah =sqrt(sum(hyper(:).^2)/(10^(SNRh/10))/numel(hyper));
rng(10,'twister')
hyper= hyper+sigmah*randn(size(hyper));
HSI=hyperConvert3D(hyper,M/sf,N/sf);

Y=F*S_bar;
SNRm=40; 
sigmah1 =sqrt(sum(Y (:).^2)/(10^(SNRm/10))/numel(Y ));
rng(10,'twister')
MSI = hyperConvert3D((Y+sigmah1*randn(size(Y))), M, N);

%% 
% MSI_HSR =  hyperConvert2D(MSI);
% X_new = hyperConvert3D(pinv(F)*MSI_HSR, M, N);
% true_image(:, 257:end, :) = X_new(:, 257:end, :);
% par.true_image = true_image;
% 
% S_bar = hyperConvert2D(true_image);
% hyper = par.H(S_bar); 
% MSI   = hyperConvert3D((F*S_bar), M, N);
% HSI   = hyperConvert3D(hyper,M/sf, N/sf );

%% blind
% [F,B]          =    Kernal_estimation(HSI, MSI,7);
% par.psf        =    B;
% par.fft_B      =    psf2otf(par.psf,sz); 
% par.fft_BT     =    conj(par.fft_B);
% par.H          =    @(z)H_z(z, par.fft_B, sf, sz,s0 );
% par.HT         =    @(y)HT_y(y, par.fft_BT, sf, sz,s0);

%% Not blind case
% brf.isblind = 1;
% % no noise   sf=8
% brf.p = 3; brf.tao=10; m=5; n=2;
% brf.alpha=0;   brf.beta=3e-4;   brf.v = 2;   
% brf.mu1=1e-3;     brf.mu2 =5e-6;  
% 
% % noise  sf=8
% % brf.p = 4; brf.tao=5; m=1; n=2; brf.v = 3;  
% % brf.alpha=2e-1;  brf.beta=2e-1;     
% % brf.mu1=1e-3;    brf.mu2 =1e-3;    
% 
% brf.iscal = 0;
% [X,~,kappa] = BRF_FusG(HSI,MSI,F, sf,brf,par,m,n);

%% blind case
sf      =    8;    s0      = 2;
psf           =    fspecial('gaussian',7,2);
par.fft_B     =    psf2otf(psf,sz);
par.fft_BT    =    conj(par.fft_B);
par.H         =    @(z)H_z(z, par.fft_B, sf, sz,s0 );
par.HT        =    @(y)HT_y(y, par.fft_BT, sf, sz,s0);
load('RHSI_CNN.mat');   
RHSI = RHSI_CNN(s0:sf:end,s0:sf:end,:);
% load('RHSI.mat');  
brf.isblind = 1;
brf.p = 3; brf.tao = 20; m = 2; n = 1;  brf.iscal = 0; brf.v = 2;
brf.alpha = 2e-1;  brf.beta = 1e-3;  brf.mu1=1e-3;  brf.mu2 =1e-4; 

[X,~,kappa] = BRF_FusG(RHSI,MSI,F,sf,brf,par,m,n);
X = RHSI_CNN;
[PSNR,RMSE,ERGAS,SAM, ~,SSIM,~,~] = quality_assessment(double(im2uint8(par.true_image)),double(im2uint8(X)),0,1/sf);
fprintf('PSNR=%0.3f, SSIM=%0.3f, ERGAS=%0.3f, SAM=%0.3f, RMSE=%0.3f  \n',PSNR,SSIM,ERGAS,SAM,RMSE);

%% display
% subplot(121); imshow(func_hyperImshow(X,[1,2,3])); 
% subplot(122); imshow(func_hyperImshow(true_image,[1,2,3])); 

[PSNR,RMSE,ERGAS,SAM, ~,SSIM,~,~] = quality_assessment(double(im2uint8(true_image)),double(im2uint8(X)),0,1/sf);
% fprintf('PSNR=%0.3f, SSIM=%0.3f, ERGAS=%0.3f, SAM=%0.3f, RMSE=%0.3f  \n',PSNR,SSIM,ERGAS,SAM,RMSE);





