function [X, scores] = run_sbsf(dataset, result_dir, options)
% Blind fusion. Optional options fields override the simple default settings.
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root, 'functions')); 
if nargin < 2 || isempty(result_dir), result_dir = fullfile(root, 'results', dataset); end
if nargin < 3, options = struct(); end
rng(10, 'twister');
obs = load(fullfile(root, 'data', [dataset '_observations.mat']));
cnn = load(fullfile(result_dir, 'RHSI_CNN.mat'));
assert(isequal(size(cnn.RHSI_CNN), size(obs.true_image)), 'CNN output dimensions do not match dataset.');
[M, N, ~] = size(obs.true_image);
brf.isblind = 1; brf.p = 3; brf.tao = 3000;
brf.alpha = 0.02; brf.beta = 1e-3; brf.mu1 = 1e-3; brf.mu2 = 5e-4;
brf.v = 2; brf.iscal = 0; brf.show_progress = false;
sf = 1; s0 = 1; kernel_size = 3; sigma = 4; outer = 6; inner = 1;
if strcmp(dataset, 'superballs')
    brf.p = 4; brf.tao = 100; brf.mu2 = 1e-6;
    sf = 4; kernel_size = 5; sigma = 1.5; outer = 2;
end
names = fieldnames(options);
for i = 1:numel(names)
    name = names{i};
    assert(isfield(brf, name) || ismember(name, {'outer', 'inner', 'sf', 'kernel_size', 'sigma'}), ...
        'Unknown SBSF option: %s', name);
    if isfield(brf, name), brf.(name) = options.(name); end
end
if isfield(options, 'outer'), outer = options.outer; end
if isfield(options, 'inner'), inner = options.inner; end
if isfield(options, 'sf'), sf = options.sf; end
if isfield(options, 'kernel_size'), kernel_size = options.kernel_size; end
if isfield(options, 'sigma'), sigma = options.sigma; end
assert(isscalar(sf) && sf >= 1 && sf == fix(sf) && all(mod([M N], sf) == 0), ...
    'Internal sf must be a positive integer dividing both image dimensions.');
assert(isscalar(kernel_size) && kernel_size >= 1 && mod(kernel_size, 2) == 1 ...
    && kernel_size <= min(M, N), 'Gaussian kernel size must be a positive odd integer.');
assert(isscalar(sigma) && isfinite(sigma) && sigma > 0, 'Gaussian sigma must be positive.');
par.s0 = s0;
par.true_image = obs.true_image; % Used only if intermediate diagnostics are enabled.
par.fft_B = psf2otf(fspecial('gaussian', kernel_size, sigma), [M N]);
RHSI = cnn.RHSI_CNN(s0:sf:end, s0:sf:end, :);
[X, R, kappa] = BRF_FusG(RHSI, obs.MSI, obs.F, sf, brf, par, outer, inner);
assert(all(isfinite(X(:))), 'SBSF produced nonfinite values; reject this configuration.');
% Keep the original metric protocol: uint8, full image, mean band PSNR.
% ERGAS uses the observation scale, not the internal fusion sampling factor.
[PSNR, RMSE, ERGAS, SAM, ~, SSIM] = quality_assessment( ...
    double(im2uint8(obs.true_image)), double(im2uint8(X)), 0, 1/obs.sf);
scores = struct('PSNR', PSNR, 'SSIM', SSIM, 'ERGAS', ERGAS, 'SAM', SAM, 'RMSE', RMSE);
fprintf('%s: PSNR=%.3f, SSIM=%.4f, ERGAS=%.3f, SAM=%.3f, RMSE=%.3f\n', ...
    dataset, PSNR, SSIM, ERGAS, SAM, RMSE);
save(fullfile(result_dir, 'fusion.mat'), 'X', 'R', 'kappa', 'scores', 'brf', 'sf', 's0', 'kernel_size', 'sigma', 'outer', 'inner');
end
