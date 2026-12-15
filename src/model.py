from torch import nn


class ECGCNN(nn.Module):
    def __init__(self, channels=(16, 64), n_leads=12, n_classes=5):
        super().__init__()
        layers, prev = [], n_leads
        for ch in channels:
            layers += [nn.Conv1d(prev, ch, kernel_size=7, padding=3),
                       nn.BatchNorm1d(ch), nn.ReLU(), nn.MaxPool1d(4)]
            prev = ch
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(prev, n_classes)

    def forward(self, x):
        return self.head(self.pool(self.features(x)).squeeze(-1))