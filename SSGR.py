"""Spectral super-resolution guided registration (stage 2)."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
from torch import nn
from torch.utils.data import DataLoader

from model1 import HSI_MSI_Data_Ours, Spectral_net_conv, spectral_smoooth_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['pavia', 'superballs'], default='pavia')
    parser.add_argument('--data-dir', type=Path, default=Path(__file__).parent / 'data')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--seed', type=int, default=10)
    parser.add_argument('--lr', type=float, default=0.004)
    parser.add_argument('--gamma', type=float, default=0.0005)
    parser.add_argument('--subspace', type=int, help='Default: Pavia 10, Superballs 6')
    parser.add_argument('--kernel1', type=int, choices=[3, 5, 7, 9], help='Default: Pavia 3, Superballs 5')
    parser.add_argument('--kernel2', type=int, choices=[3, 5, 7, 9], default=3)
    parser.add_argument('--epochs', type=int, default=151)
    parser.add_argument('--iterations', type=int, help='Default: Pavia 10, Superballs 5')
    parser.add_argument('--patch-size', type=int, default=32)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=48)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if args.subspace is None:
        args.subspace = 10 if args.dataset == 'pavia' else 6
    if args.kernel1 is None:
        args.kernel1 = 3 if args.dataset == 'pavia' else 5
    if args.iterations is None:
        args.iterations = 10 if args.dataset == 'pavia' else 5
    if min(args.epochs, args.iterations, args.patch_size, args.stride, args.batch_size) < 1 or args.subspace < 2:
        parser.error('Counts must be positive and subspace must be at least 2.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    device = torch.device(args.device)
    output_dir = args.output_dir or Path(__file__).parent / 'results' / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    mat = sio.loadmat(args.data_dir / f'{args.dataset}_observations.mat')
    HSI0 = mat['unregisHsi'].transpose(2, 0, 1)
    MSI0 = mat['MSI'].transpose(2, 0, 1)
    reference = mat['true_image']  # Evaluation only; never used in the loss.
    sf = int(mat['sf'].item())
    if args.patch_size > min(HSI0.shape[1:]) or args.subspace > HSI0.shape[0]:
        parser.error('Patch size or subspace exceeds the HSI dimensions.')
    HSI3 = HSI0.reshape(HSI0.shape[0], -1)
    U, _, _ = np.linalg.svd(HSI3 @ HSI3.T)
    Dic = U[:, :args.subspace]
    model = Spectral_net_conv(MSI0.shape[0], args.subspace, args.kernel1, args.kernel2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-7)
    loss_func = nn.MSELoss()
    HSI_aug = [HSI0]
    MSI_BS = MSI0[:, ::sf, ::sf]
    history = []
    start = time.perf_counter()
    for iteration in range(args.iterations):
        train_hs, train_ms = [], []
        for HSI in HSI_aug:
            HSA = np.tensordot(Dic.T, HSI, axes=([1], [0]))
            for j in range(0, HSI.shape[1] - args.patch_size + 1, args.stride):
                for k in range(0, HSI.shape[2] - args.patch_size + 1, args.stride):
                    train_hs.append(HSA[:, j:j+args.patch_size, k:k+args.patch_size])
                    train_ms.append(MSI_BS[:, j:j+args.patch_size, k:k+args.patch_size])
        train_data = HSI_MSI_Data_Ours(torch.from_numpy(np.stack(train_hs)).float(),
                                      torch.from_numpy(np.stack(train_ms)).float())
        train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
        model.train()
        for epoch in range(args.epochs):
            for target, inputs in train_loader:
                output = model(inputs.to(device))
                loss = loss_func(output, target.to(device)) + args.gamma * spectral_smoooth_loss(output)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            inputs = torch.from_numpy(MSI0.copy()).float().unsqueeze(0).to(device)
            coefficients = model(inputs)[0].cpu().numpy()
        Targ_X = np.tensordot(Dic, coefficients, axes=([1], [0]))
        HSI_aug.append(Targ_X[:, ::sf, ::sf])
        RHSI_CNN = Targ_X.transpose(1, 2, 0)
        # Match MATLAB im2uint8 followed by mean per-band PSNR.
        estimate = np.floor(np.clip(RHSI_CNN, 0, 1) * 255 + 0.5)
        truth = np.floor(np.clip(reference, 0, 1) * 255 + 0.5)
        mse = np.mean((estimate - truth) ** 2, axis=(0, 1))
        psnr = float(np.mean(10 * np.log10(255**2 / np.maximum(mse, 1e-20))))
        row = dict(iteration=iteration + 1, loss=float(loss.item()), psnr_uint8=psnr)
        history.append(row)
        print(f'{args.dataset} {iteration+1}/{args.iterations}: loss={row["loss"]:.6f}, PSNR={psnr:.3f} dB', flush=True)
    # Save the last iteration; no reference-based checkpoint selection.
    sio.savemat(output_dir / 'RHSI_CNN.mat', {'RHSI_CNN': RHSI_CNN})
    torch.save({'model': model.state_dict(), 'Dic': Dic, 'config': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}, output_dir / 'model.pt')
    record = dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  torch_version=torch.__version__, device=str(device),
                  seconds=time.perf_counter() - start, history=history)
    (output_dir / 'training.json').write_text(json.dumps(record, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
