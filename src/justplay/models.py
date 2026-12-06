"""Three models, each a small step up from the last.

cnn   : conv layers read each frame (with some neighbours) -> 88 frame logits
crnn  : cnn + bidirectional GRU, so each frame also sees the whole chunk
onset : crnn + a second head that predicts where notes START; the frame head
        gets that onset prediction as an extra input
of    : Onsets-and-Frames style: separate onset and frame networks (see OnsetsFrames)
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


class AcousticStack(nn.Module):
    """Conv layers over (time, frequency) then a per-frame projection."""
    def __init__(self, width, hidden):
        super().__init__()
        self.convs = nn.Sequential(conv_block(1, width), conv_block(width, 2 * width),
                                   conv_block(2 * width, 4 * width))
        self.proj = nn.Sequential(nn.Linear(4 * width * (N_MELS // 8), hidden), nn.ReLU(), nn.Dropout(0.3))

    def forward(self, x):
        b, t, _ = x.shape
        h = self.convs(x.unsqueeze(1))
        return self.proj(h.permute(0, 2, 1, 3).reshape(b, t, -1))


class OnsetsFrames(nn.Module):
    """Onsets-and-Frames style (Hawthorne et al., 2018).

    Two separate acoustic stacks: one only learns where notes START, the other
    learns which keys are sounding. The frame RNN reads the frame activations
    together with the onset probabilities, so a note is "on" mainly when an
    onset started it. Onset probabilities are detached there, so the onset stack
    is trained only by the onset loss (as in the paper).
    """
    kind = "of"

    def __init__(self, width=32, hidden=512):
        super().__init__()
        self.onset_stack = AcousticStack(width, hidden)
        self.onset_rnn = nn.GRU(hidden, hidden // 2, batch_first=True, bidirectional=True)
        self.onset_head = nn.Linear(hidden, N_KEYS)
        self.frame_stack = AcousticStack(width, hidden)
        self.frame_act = nn.Linear(hidden, N_KEYS)
        self.frame_rnn = nn.GRU(2 * N_KEYS, hidden // 2, batch_first=True, bidirectional=True)
        self.frame_head = nn.Linear(hidden, N_KEYS)

    def forward(self, x):
        h, _ = self.onset_rnn(self.onset_stack(x))
        onset = self.onset_head(h)
        act = torch.sigmoid(self.frame_act(self.frame_stack(x)))
        h, _ = self.frame_rnn(torch.cat([act, torch.sigmoid(onset).detach()], dim=-1))
        return {"frame": self.frame_head(h), "onset": onset}


def build_model(kind, width=16, hidden=None):
    """Create any model by name; hidden=None uses each model's default."""
    if kind == "of":
        return OnsetsFrames(width, hidden or 512)
    return Transcriber(kind, hidden=hidden or 256, width=width)


def load_checkpoint(path, device="cpu"):
    """-> (model in eval mode on device, checkpoint dict)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    m = build_model(ck["kind"], ck.get("width", 16), ck.get("hidden"))
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck
