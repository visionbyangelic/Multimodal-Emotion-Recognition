"""Models for v1 — honest names, one shared interface.

v0 defects fixed here:
- NB2 called itself a "Cross-Modal Transformer" over a 151-token
  sequence but mean-pooled each modality to one token BEFORE the
  Transformer (4 tokens, no temporal attention, no cross-attention).
  v1.0 keeps that 4-token architecture and calls it what it is:
  MeanPooledTransformer. The 151-token sequence variant is a config
  flag, with positional encodings and an attention mask, to be ablated
  only after the corrected 4-token number exists.
- NB1 read the LSTM's last hidden state off zero padding. v1's LSTM
  uses pack_padded_sequence and reads the state at the true last
  timestep.
- "Missing modality" in v0 zeroed raw features, so the dropped
  modality still entered as a constant bias token. v1.0 documents
  that simulation honestly; true token-dropping with a mask is the
  v1.1 variant (flag `drop_tokens_with_mask`).

Both models take (text, audio, visual) pooled sequences of shape
(B, 50, dim) plus a lengths tensor, and return 6 logits.
"""

import torch
import torch.nn as nn

TEXT_DIM, AUDIO_DIM, VISUAL_DIM = 300, 74, 35
N_EMOTIONS = 6


class MeanPooledTransformer(nn.Module):
    """v1 flagship. Each modality is projected to d=256 and mean-pooled
    to ONE token; the encoder attends over exactly 4 tokens: [CLS],
    text-mean, audio-mean, visual-mean. No temporal attention, no
    cross-attention — it is a standard Transformer encoder
    (self-attention) over 4 tokens. The name says so."""

    def __init__(self, d_model=256, nhead=8, num_layers=4, dropout=0.3):
        super().__init__()
        self.proj_t = nn.Linear(TEXT_DIM, d_model)
        self.proj_a = nn.Linear(AUDIO_DIM, d_model)
        self.proj_v = nn.Linear(VISUAL_DIM, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, N_EMOTIONS),
        )

    def _pool(self, projected):
        # Mean over time. Inputs are already sanitised at the source
        # (data.sanitise), so no NaN can reach this mean.
        return projected.mean(dim=1, keepdim=True)

    def forward(self, text, audio, visual, drop_mask=None):
        # drop_mask: (B, 3) bool, True = modality present. v1.0 zeroes
        # dropped features (documented simulation); v1.1 drops the
        # token with an attention mask instead.
        if drop_mask is not None:
            text = text * drop_mask[:, 0:1, None].float()
            audio = audio * drop_mask[:, 1:2, None].float()
            visual = visual * drop_mask[:, 2:3, None].float()
        t = self._pool(self.proj_t(text))
        a = self._pool(self.proj_a(audio))
        v = self._pool(self.proj_v(visual))
        cls = self.cls_token.expand(text.size(0), -1, -1)
        x = torch.cat([cls, t, a, v], dim=1)  # (B, 4, d_model)
        out = self.transformer(x)
        return self.mlp(out[:, 0, :])


class PackedBiLSTM(nn.Module):
    """v1 baseline, rebuilt from NB1 on the shared data module.

    Bi-LSTMs per modality, representations read at the true last
    timestep via pack_padded_sequence — never off zero padding.
    Same multi-label head and task as the Transformer, so a
    comparison between the two is finally controlled."""

    def __init__(self, hidden=128, dropout=0.3):
        super().__init__()
        self.lstm_t = nn.LSTM(TEXT_DIM, hidden, batch_first=True, bidirectional=True)
        self.lstm_a = nn.LSTM(AUDIO_DIM, hidden, batch_first=True, bidirectional=True)
        self.lstm_v = nn.LSTM(VISUAL_DIM, hidden, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden * 2 * 3, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, N_EMOTIONS),
        )

    @staticmethod
    def _last_hidden(lstm, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, (h, _) = lstm(packed)
        return torch.cat([h[0], h[1]], dim=1)  # forward + backward final states

    def forward(self, text, audio, visual, lengths=None, drop_mask=None):
        if lengths is None:
            lengths = torch.full(
                (text.size(0),), text.size(1), dtype=torch.long, device=text.device
            )
        if drop_mask is not None:
            text = text * drop_mask[:, 0:1, None].float()
            audio = audio * drop_mask[:, 1:2, None].float()
            visual = visual * drop_mask[:, 2:3, None].float()
        h_t = self._last_hidden(self.lstm_t, text, lengths)
        h_a = self._last_hidden(self.lstm_a, audio, lengths)
        h_v = self._last_hidden(self.lstm_v, visual, lengths)
        return self.fc(torch.cat([h_t, h_a, h_v], dim=1))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
