

%%
clear;  %clc ;

% addpath
addpath functions
addpath data ;

%% Pavia  U/C
true_image   =   imread('.\data\original_rosis.tif');
true_image   =   true_image(1:256,1:256,11:end);

% true_image=load('.\data\Pavia_Center.mat');
% true_image=true_image.pavia;
% true_image=true_image(1:256,1:256,10:end);
true_image   =   double(true_image); 
true_image   =   true_image/max(true_image(:));
par.true_image = true_image ;
[M,N,L]      =   size(true_image);

sf = 8;   s0 = 1;   sz = [M N];  par.sf=sf;
par.psf        =    fspecial('gaussian',7,2);
% psf        =    ones(sf)/(sf^2);
par.fft_B      =    psf2otf(par.psf,sz);
par.fft_BT     =    conj(par.fft_B);
par.H          =    @(z)H_z(z, par.fft_B, sf, sz,s0 );
par.HT         =    @(y)HT_y(y, par.fft_BT, sf, sz,s0);

R = load('.\data\R.mat');
R = R.R; 
F = R(:,6:end-5); 
for band = 1:size(F,1)
        div = sum(F(band,:));
        for i = 1:size(F,2)
            F(band,i) = F(band,i)/div;
        end
end
par.R = F;  % Spectral dowmsamping operator

S_bar = hyperConvert2D(true_image);
hyper = par.H(S_bar); 
MSI   = hyperConvert3D((F*S_bar), M, N);
HSI   = hyperConvert3D(hyper,M/sf, N/sf );

%%  CAVE
% true_image   =   load('.\data\superballs.mat');
% true_image   =   true_image.S ;
% true_image   =   double(true_image); 
% true_image   =   true_image/max(true_image(:));
% par.true_image = true_image ;
% [M,N,L]      =   size(true_image);
% 
% 
% sf = 16;  s0 = 1;  sz = [M N];  par.sf=sf;
% psf            =    fspecial('gaussian',7,2);
% par.fft_B      =    psf2otf(psf,sz);
% par.fft_BT     =    conj(par.fft_B);
% par.H          =    @(z)H_z(z, par.fft_B, sf, sz,s0 );
% par.HT         =    @(y)HT_y(y, par.fft_BT, sf, sz,s0);
% 
% F = create_F();
%  for band = 1:size(F,1)
%         div = sum(F(band,:));
%         for i = 1:size(F,2)
%             F(band,i) = F(band,i)/div;
%         end
%  end
% 
% S_bar = hyperConvert2D(true_image );
% hyper= par.H(S_bar); % Ä£ºý+½µ²ÉÑù ¼´BS
% MSI = hyperConvert3D((F*S_bar), M, N);
% HSI =hyperConvert3D(hyper,M/sf, N/sf );


%% add noise
SNRh=35;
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

%% generate unregistered_HSI
unregisHsi = HSI;

% make transform to hsi

unregisHsi = imrotate(unregisHsi,2);         % rotation

% unregisHsi = imtranslate(unregisHsi,[1, 1]); % translation

% unregisHsi = imresize(unregisHsi,1.1);     % scaling  sf=4; s0=1; fspecial('gaussian',15,6);

% unregisHsi = barrel_distortion (unregisHsi, -1e-4);  % barrel_distortion  sf=4; s0=1; fspecial('gaussian',11,3);

% a = 0.5; tran_matrix=[1 a 0; a 1 0; 0 0 1];        % flip
% tform  =  maketform("affine",tran_matrix);
% unregisHsi = imtransform(unregisHsi,tform);

unregisHsi = unregisHsi(1:M/sf,1:N/sf,:); 

%% save

save(['.\data\','Pavia_HSI.mat'],'unregisHsi');
fprintf(' Unaligned HSI is generated. \n')


