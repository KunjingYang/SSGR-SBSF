function Generate_unregistered_HSI(dataset)
% Stage 1: shared observations for MATLAB and Python.
if nargin < 1, dataset = 'pavia'; end
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root, 'functions'));
rng(10, 'twister');
switch lower(dataset)
    case 'pavia'
        image = load(fullfile(root, 'data', 'Pavia_University.mat'));
        true_image = double(image.pavia);
        % Already cropped: rows/columns 1:256, original bands 11:103.
        assert(isequal(size(true_image), [256 256 93]), 'Expected a 256-by-256-by-93 Pavia crop.');
        response = load(fullfile(root, 'data', 'R.mat'));
        F = response.R(:, 6:end-5);
        sf = 8;
    case 'superballs'
        image = load(fullfile(root, 'data', 'superballs.mat'));
        true_image = double(image.S);
        F = create_F();
        sf = 16;
    otherwise
        error('Unknown dataset: %s', dataset);
end
true_image = true_image / max(true_image(:));
F = F ./ sum(F, 2);
[M, N, ~] = size(true_image);
psf = fspecial('gaussian', 7, 2);
fft_B = psf2otf(psf, [M N]);
HSI = Gaussian_downsample(true_image, fft_B, sf, 1);
MSI = hyperConvert3D(F * hyperConvert2D(true_image), M, N);
SNRh = 35; SNRm = 40;
HSI = HSI + sqrt(sum(HSI(:).^2) / (10^(SNRh/10) * numel(HSI))) * randn(size(HSI));
rng(10, 'twister');
MSI = MSI + sqrt(sum(MSI(:).^2) / (10^(SNRm/10) * numel(MSI))) * randn(size(MSI));
% Preserve the original demo's loose rotation and top-left crop.
rotation = 2;
unregisHsi = imrotate(HSI, rotation);
unregisHsi = unregisHsi(1:M/sf, 1:N/sf, :);
save(fullfile(root, 'data', [dataset '_observations.mat']), ...
    'unregisHsi', 'MSI', 'true_image', 'F', 'sf', 'SNRh', 'SNRm', 'rotation');
fprintf('Saved %s observations (sf=%d, HSI/MSI SNR=%d/%d dB).\n', dataset, sf, SNRh, SNRm);
end
