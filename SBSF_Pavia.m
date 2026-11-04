
clear
load('.\data\R.mat');
addpath('tensor_toolbox_2.6','functions')

% true_image=load('.\data\Pavia_Center.mat');
% true_image=true_image.pavia;
% true_image=true_image(1:256,1:256,10:end);
true_image   =   imread('.\data\original_rosis.tif');
true_image   =   true_image(1:256,1:256,11:end);
true_image=double(true_image); 
true_image=true_image/max(true_image(:));
par.true_image = true_image;
[M,N,L]=size(true_image);


sf =8;  s0=1;  sz=[M N];  par.s0 = s0;
psf        =    fspecial('gaussian',7,2);
par.fft_B      =    psf2otf(psf,sz);
par.fft_BT     =    conj(par.fft_B);
par.H          =    @(z)H_z(z, par.fft_B, sf, sz,s0 );
par.HT         =    @(y)HT_y(y, par.fft_BT, sf, sz,s0);

F=R; F = F(:,6:end-5);
for band = 1:size(F,1)
        div = sum(F(band,:));
        for i = 1:size(F,2)
            F(band,i) = F(band,i)/div;
        end
end
% save('F.mat','F')
S_bar = hyperConvert2D(true_image);
hyper= par.H(S_bar); % Ä£ºý+½µ²ÉÑù ¼´BS
MSI = hyperConvert3D((F*S_bar), M, N);
HSI = hyperConvert3D(hyper,M/sf, N/sf );


% SNRh=35;
% hyper= par.H(S_bar);
% sigmah =sqrt(sum(hyper(:).^2)/(10^(SNRh/10))/numel(hyper));
% rng(10,'twister')
% hyper= hyper+sigmah*randn(size(hyper));
% HSI=hyperConvert3D(hyper,M/sf,N/sf);
% 
Y=F*S_bar;
SNRm=40; 
sigmah1 =sqrt(sum(Y (:).^2)/(10^(SNRm/10))/numel(Y ));
rng(10,'twister')
MSI = hyperConvert3D((Y+sigmah1*randn(size(Y))), M, N);


%% no-blind
% brf.isblind = 0;
% % no noise
% brf.p = 60; brf.tao=5; m=2; n=3;
% brf.alpha=7.5e-2; brf.beta=1e-5;  brf.v = 2;
% brf.mu1=1e-3;     brf.mu2 =3e-5;
% 
% brf.iscal = 1;
% [X,~,kappa] = BRF_FusG(HSI,MSI,F, sf,brf,par,m,n);

%% blind case
sf      =    4;    s0      =  1;
psf           =    fspecial('gaussian', 5, 2);
par.fft_B     =    psf2otf(psf,sz);
par.fft_BT    =    conj(par.fft_B);
par.H         =    @(z)H_z(z, par.fft_B, sf, sz,s0 );
par.HT        =    @(y)HT_y(y, par.fft_BT, sf, sz,s0);
load('RHSI_CNN.mat');   
RHSI = RHSI_CNN(s0:sf:end,s0:sf:end,:);
% load('RHSI.mat');  
brf.isblind = 1;
brf.p = 3; brf.tao = 50; m = 6; n = 1;  brf.iscal = 1; brf.v = 2;
brf.alpha = 2e-1;  brf.beta = 1e-3;  brf.mu1=1e-3;  brf.mu2 =5e-4; 

[X,Res,kappa] = BRF_FusG(RHSI,MSI,F,sf,brf,par,m,n);

%% semi-blind
% brf.isblind = 1;
% brf.p = 7;  brf.tao = 2;  m = 10;  n = 1;   brf.iscal = 1; brf.v = 2;
% brf.alpha = 1.5e-1;  brf.beta = 2e-3;  brf.mu1=1e-3;  brf.mu2 =1e-6; 
% 
% [X,~,kappa] = BRF_FusG(HSI,MSI,F,sf,brf,par,m,n);


%%
subplot(121); imshow(func_hyperImshow(X,[30,60,90])); 
subplot(122); imshow(func_hyperImshow(true_image,[30,60,90])); 



