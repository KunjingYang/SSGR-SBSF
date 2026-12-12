"""Small network and training helpers used by SSGR."""
import torch
from torch import nn
from torch.utils.data import Dataset


class Spectral_net_conv(nn.Module):
    def __init__(self, h, H, kernel1=5, kernel2=3):
        super().__init__()
        self.conv1 = nn.Conv2d(h, 3*h, kernel1, padding=kernel1//2)
        self.conv2 = nn.Conv2d(4*h, H, kernel2, padding=kernel2//2)

    def forward(self, x):
        x1 = torch.sin(self.conv1(x))
        return self.conv2(torch.cat([x, x1], dim=1))


def spectral_smoooth_loss(y_pred):
    """Original regularizer, including coefficient channels 1 and -1.

    These are subspace coefficients, not adjacent spectral bands. Keep this
    expression unchanged when comparing against the original implementation.
    """
    dy = torch.abs(y_pred[:, :, 1:, :] - y_pred[:, :, :-1, :])
    dx = torch.abs(y_pred[:, :, :, 1:] - y_pred[:, :, :, :-1])
    dz = torch.abs(y_pred[:, 1, :, :] - y_pred[:, -1, :, :])
    return dx.mean() + dy.mean() + dz.mean()


class HSI_MSI_Data_Ours(Dataset):
    def __init__(self, train_hs, train_ms):
        self.train_hs = train_hs
        self.train_ms = train_ms

    def __getitem__(self, index):
        return self.train_hs[index], self.train_ms[index]

    def __len__(self):
        return len(self.train_hs)
