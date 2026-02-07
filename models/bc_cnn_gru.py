import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, in_channels: int = 3, emb_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(128, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x)
        x = x.flatten(1)
        return self.proj(x)


class BcCnnGru(nn.Module):
    def __init__(self, emb_dim: int = 256, hidden_dim: int = 256) -> None:
        super().__init__()
        self.encoder = SmallCNN(3, emb_dim)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.head_dxdy = nn.Linear(hidden_dim, 2)

    def forward(self, x: torch.Tensor):
        b, k, c, h, w = x.shape
        x = x.view(b * k, c, h, w)
        emb = self.encoder(x)
        emb = emb.view(b, k, -1)
        out, _ = self.gru(emb)
        last = out[:, -1]
        dxdy = self.head_dxdy(last)
        return dxdy
