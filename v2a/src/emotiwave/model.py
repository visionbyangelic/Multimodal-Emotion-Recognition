"""Models for v1 - honest names, one shared interface.

v0 defects fixed here:
- NB2 called itself a "Cross-Modal Transformer" over a 151-token
  sequence but mean-pooled each modality to one token BEFORE the
  Transformer (4 tokens, no temporal attention, no cross-attention).
  v1.0 keeps that 4-token architecture and calls it what it is:
  MeanPooledTransformer. The 151-token sequence variant was a config
  flag in v1; in v2a it is implemented as SequenceTransformer below
  (modality-type embeddings + within-modality sinusoidal position,
  token-dropping via key_padding_mask), to be run only after the
  corrected 4-token number exists - which it now does (0.6400).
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

import math

import torch
import torch.nn as nn

TEXT_DIM, AUDIO_DIM, VISUAL_DIM = 300, 74, 35
N_EMOTIONS = 6


class MeanPooledTransformer(nn.Module):
    """v1 flagship. Each modality is projected to d=256 and mean-pooled
    to ONE token; the encoder attends over exactly 4 tokens: [CLS],
    text-mean, audio-mean, visual-mean. No temporal attention, no
    cross-attention - it is a standard Transformer encoder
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
    timestep via pack_padded_sequence - never off zero padding.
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


class SequenceTransformer(nn.Module):
    """v2a (Lever 1). The 151-token variant v1 only had as a config
    flag: the 50 pooled bins per modality become tokens - [CLS] + 50
    text + 50 audio + 50 visual = 151 - so the encoder can attend
    over time within a segment instead of over three modality means.
    Projectors, d_model 256, nhead 8, num_layers 4 and dropout 0.3
    are kept IDENTICAL to MeanPooledTransformer, so the comparison
    isolates temporal structure, not capacity. The MLP head on [CLS]
    is unchanged.

    Positional encoding is the design decision that decides whether
    this works, so it is two additive embeddings, never one position
    over 0-150:
    - a modality-type embedding: 3 learned vectors (text / audio /
      visual), one per token's modality;
    - a within-modality sinusoidal position 0-49 inside each
      modality's block.
    [CLS] gets the text modality embedding and position 0. A single
    0-150 position would conflate "position 5" across the three
    modality blocks and leave modality identity implicit - and a
    broken positional encoding silently turns this back into a
    mean-pooler, which is why tests/test_sequence.py checks it.

    Drop-mask semantics differ from v1 on purpose: v1 zeroes dropped
    features (the dropped modality still enters as a constant bias
    token); this model DROPS the tokens via key_padding_mask, so a
    dropped modality cannot influence the [CLS] output at all. The
    v2a ablation is therefore a real missing-modality test - do not
    compare its retentions against v1's zeroed-feature retentions
    as if they were the same measurement."""

    def __init__(self, d_model=256, nhead=8, num_layers=4, dropout=0.3):
        super().__init__()
        self.proj_t = nn.Linear(TEXT_DIM, d_model)
        self.proj_a = nn.Linear(AUDIO_DIM, d_model)
        self.proj_v = nn.Linear(VISUAL_DIM, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        # Modality-type embedding: row 0 = text, 1 = audio, 2 = visual.
        self.mod_emb = nn.Parameter(torch.zeros(3, d_model))
        # Within-modality sinusoidal position, 0-49. A buffer, not a
        # parameter: it cannot memorise bin indices. (d_model is 256
        # in every config, so the even/odd split below is exact.)
        pos = torch.zeros(50, d_model)
        position = torch.arange(50, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pos[:, 0::2] = torch.sin(position * div)
        pos[:, 1::2] = torch.cos(position * div)
        self.register_buffer("pos", pos)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(d_model, N_EMOTIONS),
        )

    def forward(self, text, audio, visual, drop_mask=None):
        # drop_mask: (B, 3) bool, True = modality present. Dropped
        # modalities' tokens are MASKED (key_padding_mask), not
        # zeroed - see the class docstring.
        t = self.proj_t(text) + self.mod_emb[0] + self.pos[:50]
        a = self.proj_a(audio) + self.mod_emb[1] + self.pos[:50]
        v = self.proj_v(visual) + self.mod_emb[2] + self.pos[:50]
        cls = (self.cls_token + self.mod_emb[0] + self.pos[0]).expand(
            text.size(0), -1, -1)
        x = torch.cat([cls, t, a, v], dim=1)  # (B, 151, d_model)
        pad_mask = None
        if drop_mask is not None:
            # (B, 3) modality mask -> (B, 151) token mask. True means
            # "ignore this position" for nn.TransformerEncoder.
            # The [CLS] token (position 0) is never masked.
            keep = drop_mask
            pad_mask = torch.ones(text.size(0), 151, dtype=torch.bool,
                                  device=text.device)
            pad_mask[:, 0] = False
            pad_mask[:, 1:51] = ~keep[:, 0:1]
            pad_mask[:, 51:101] = ~keep[:, 1:2]
            pad_mask[:, 101:151] = ~keep[:, 2:3]
        out = self.transformer(x, src_key_padding_mask=pad_mask)
        return self.mlp(out[:, 0, :])


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
