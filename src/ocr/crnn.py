import cv2
import torch
import torch.nn as nn

from src.plate_processing.plate_preprocess import preprocess_plate

CHARS = "0123456789 "        # space = position of the Arabic word
IMG_H, IMG_W = 64, 224
BLANK = 0


def encode(text):
    return [CHARS.index(c) + 1 for c in text]


def decode_ids(ids):
    out, prev = [], BLANK
    for i in ids:
        if i != prev and i != BLANK:
            out.append(CHARS[i - 1])
        prev = i
    return "".join(out)


def to_tensor(bgr):
    g = preprocess_plate(bgr)
    g = cv2.resize(g, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(g).float().div(255).sub(0.5).div(0.5).unsqueeze(0)


class CRNN(nn.Module):
    def __init__(self, n_cls=len(CHARS) + 1):
        super().__init__()

        def blk(i, o):
            return [nn.Conv2d(i, o, 3, padding=1, bias=False),
                    nn.BatchNorm2d(o), nn.ReLU(True)]

        self.cnn = nn.Sequential(
            *blk(1, 32), nn.MaxPool2d(2),        # 64x224 -> 32x112
            *blk(32, 64), nn.MaxPool2d(2),       # -> 16x56
            *blk(64, 128), nn.MaxPool2d(2),      # -> 8x28
            *blk(128, 128), nn.MaxPool2d((2, 1)))  # -> 4x28
        self.rnn = nn.LSTM(128 * 4, 128, num_layers=2, bidirectional=True,
                           batch_first=True, dropout=0.2)
        self.fc = nn.Linear(256, n_cls)

    def forward(self, x):
        f = self.cnn(x)                           # B, C, 4, 28
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)
        o, _ = self.rnn(f)
        return self.fc(o)                         # B, T, classes


@torch.no_grad()
def predict(model, bgr, device):
    """Returns (text 'left right', confidence 0-1)."""
    model.eval()
    p = model(to_tensor(bgr).unsqueeze(0).to(device)).softmax(2)[0]
    conf, ids = p.max(1)
    text = " ".join(decode_ids(ids.tolist()).split())
    nb = ids != BLANK
    c = conf[nb].mean().item() if bool(nb.any()) else 0.0
    return text, c