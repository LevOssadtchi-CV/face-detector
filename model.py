import torch
import torch.nn as nn

class SmallGridNet(nn.Module):
    """
    Небольшая свёрточная сеть, приводящая к карте 13x13 logits.
    Вход: B x 3 x 416 x 416
    Выход: B x 1 x 13 x 13  (логиты для каждой ячейки)
    """
    def __init__(self, in_channels=3, base_filters=32, grid_size=13):
        super().__init__()
        # Пять блоков: conv -> relu -> maxpool  (каждый делит размер на 2) => 416 / 2^5 = 13
        self.features = nn.Sequential(
            # block1
            nn.Conv2d(in_channels, base_filters, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_filters),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # block2
            nn.Conv2d(base_filters, base_filters*2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_filters*2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # block3
            nn.Conv2d(base_filters*2, base_filters*4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_filters*4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # block4
            nn.Conv2d(base_filters*4, base_filters*8, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_filters*8),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # block5
            nn.Conv2d(base_filters*8, base_filters*16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_filters*16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        # последний conv -> 1 канал логитов
        self.head = nn.Conv2d(base_filters*16, 1, kernel_size=1)

    def forward(self, x):
        x = self.features(x)
        x = self.head(x)  # B x 1 x 13 x 13
        return x

if __name__ == "__main__":
    m = SmallGridNet()
    x = torch.randn(2,3,416,416)
    y = m(x)
    print(y.shape)  # ожидаем (2,1,13,13)
