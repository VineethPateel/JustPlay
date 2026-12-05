"""Three models, each a small step up from the last.

cnn   : conv layers read each frame (with some neighbours) -> 88 frame logits
crnn  : cnn + bidirectional GRU, so each frame also sees the whole chunk
onset : crnn + a second head that predicts where notes START; the frame head
        gets that onset prediction as an extra input
All take (batch, time, 229) log-mels and return a dict of (batch, time, 88) logits.
"""
import torch
import torch.nn as nn
from .features import N_MELS, N_KEYS


def conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
        nn.MaxPool2d((1, 2)),       # pool over frequency only; keep every time frame
        nn.Dropout(0.2),
    )


class Transcriber(nn.Module):
    def __init__(self, kind="cnn", hidden=256, width=16):
        super().__init__()
        assert kind in ("cnn", "crnn", "onset")
        self.kind = kind
        self.convs = nn.Sequential(conv_block(1, width), conv_block(width, 2 * width),
                                   conv_block(2 * width, 4 * width))
        freq_out = N_MELS // 8       # 229 -> 114 -> 57 -> 28
        self.proj = nn.Sequential(nn.Linear(4 * width * freq_out, hidden), nn.ReLU(), nn.Dropout(0.3))
        out_dim = hidden
        if kind in ("crnn", "onset"):
            self.gru = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        if kind == "onset":
            self.onset_head = nn.Linear(out_dim, N_KEYS)
            self.frame_head = nn.Linear(out_dim + N_KEYS, N_KEYS)
        else:
            self.frame_head = nn.Linear(out_dim, N_KEYS)

    def forward(self, x):
        b, t, f = x.shape
        h = self.convs(x.unsqueeze(1))                       # (b, 64, t, f')
        h = self.proj(h.permute(0, 2, 1, 3).reshape(b, t, -1))
        if self.kind in ("crnn", "onset"):
            h, _ = self.gru(h)
        if self.kind == "onset":
            onset = self.onset_head(h)
            frame = self.frame_head(torch.cat([h, torch.sigmoid(onset)], dim=-1))
            return {"frame": frame, "onset": onset}
        return {"frame": self.frame_head(h)}
