"""Model for v2b: mean-pooled fusion over native features.

This is the data-track test, not an architecture search. I keep the
v1 fusion shape (one token per modality plus a CLS token, a small
Transformer encoder over those four tokens, an MLP head) and only
change how each modality becomes its token, because the native
features have different shapes from the v1 .csd features:

- Text: masked mean of the mBERT rows up to text_len. Rows past the
  length are pad-token hidden states, so an unmasked mean would
  average padding into every short transcript.
- Audio: raw mel power is heavy tailed, so I take log1p first, then
  a small shared CNN over each one-second spectrogram slot, then a
  masked mean over slots up to spec_len.
- Vision: a small shared CNN over each face crop, then a masked
  mean over crops up to imgs_len. A clip with no usable face
  (imgs_len 0) gets a zero vision token; the modality embedding
  still marks the token as vision, so the fusion can tell "no face"
  apart from the other modalities.

GroupNorm instead of BatchNorm in the CNNs: padded slots and crops
are still pushed through the CNN (their outputs are masked out of
the mean), and BatchNorm would let those padding images contaminate
the batch statistics. GroupNorm normalises per image, so padding
cannot affect a real slot or crop.

Modality dropout (training only, p from the config, at least one
modality always survives) matches the v1 protocol and keeps the
model from leaning on a single modality.
"""

import torch
import torch.nn as nn


def masked_mean(x, lengths):
    """Mean over dim 1 using only the first `lengths` entries.

    x: [B, T, D], lengths: [B]. A length of 0 gives a zero vector,
    not a NaN: the count is clamped at 1 and the masked sum is 0.
    """
    steps = torch.arange(x.size(1), device=x.device)[None, :]
    mask = (steps < lengths[:, None]).to(x.dtype)
    summed = (x * mask[:, :, None]).sum(dim=1)
    count = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
    return summed / count


class _SlotCNN(nn.Module):
    """Small CNN shared over slots (spectrograms) or crops (faces).

    Input [B, S, C, H, W], output [B, S, out_dim] before pooling.
    Strided convolutions keep this cheap: the point is a usable
    per-slot embedding, not a vision backbone.
    """

    def __init__(self, in_channels, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.Conv2d(64, out_dim, 3, stride=2, padding=1),
            nn.GroupNorm(8, out_dim),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, x):
        b, s = x.size(0), x.size(1)
        x = x.reshape(b * s, *x.shape[2:])
        x = self.net(x).flatten(1)
        return x.reshape(b, s, -1)


class NativeMeanPooledTransformer(nn.Module):
    """Four-token fusion: [CLS], text, audio, vision.

    Same d_model, heads, layers and dropout as the v1 flagship
    unless the config says otherwise. The config is authoritative:
    the training script builds the model from the YAML values, so a
    run can never silently use different defaults from the ones
    written down.
    """

    def __init__(self, d_model=256, nhead=8, num_layers=4,
                 dropout=0.3, modality_dropout_p=0.3, n_classes=6,
                 modalities=("text", "audio", "vision")):
        super().__init__()
        self.modality_dropout_p = modality_dropout_p
        # Diagnosis probes (DIAGNOSIS.md) include a subset of the
        # modalities. The architecture does not change: an excluded
        # modality still gets its token slot, zeroed, so a probe and
        # the full model differ only in what information reaches the
        # fusion. The default keeps every existing config and
        # checkpoint behaving exactly as before.
        unknown = set(modalities) - {"text", "audio", "vision"}
        if unknown or not modalities:
            raise ValueError("bad modalities: %s" % (modalities,))
        self.modalities = tuple(modalities)
        self.text_proj = nn.Linear(768, d_model)
        self.audio_cnn = _SlotCNN(1)
        self.audio_proj = nn.Linear(64, d_model)
        self.vision_cnn = _SlotCNN(3)
        self.vision_proj = nn.Linear(64, d_model)
        self.token_norm = nn.LayerNorm(d_model)
        # One learned embedding per modality, added to its token.
        self.mod_emb = nn.Parameter(torch.zeros(3, d_model))
        nn.init.normal_(self.mod_emb, std=0.02)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout,
            batch_first=True)
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=num_layers)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def _modality_dropout(self, tokens):
        """Zero whole modality tokens with prob p (training only).

        At least one modality always survives: a row where all three
        were dropped keeps one at random, so the CLS token never has
        to classify from nothing.
        """
        if not self.training or self.modality_dropout_p <= 0:
            return tokens
        # Dropout applies only among the included modalities. An
        # excluded token is already zero and stays zero; the rescue
        # below picks among included modalities only, so a
        # single-modality probe can never lose its one signal.
        included = [i for i, name in enumerate(
            ("text", "audio", "vision")) if name in self.modalities]
        keep = torch.zeros(tokens.size(0), 3, dtype=torch.bool,
                           device=tokens.device)
        keep[:, included] = torch.rand(
            tokens.size(0), len(included), device=tokens.device
        ) >= self.modality_dropout_p
        none_kept = ~keep.any(dim=1)
        if none_kept.any():
            pick = torch.randint(
                0, len(included), (int(none_kept.sum()),),
                device=tokens.device)
            rescue = torch.tensor(included, device=tokens.device)[pick]
            keep[none_kept, rescue] = True
        return tokens * keep[:, :, None].to(tokens.dtype)

    def forward(self, text, audio, vision,
                text_len, spec_len, imgs_len):
        if "text" in self.modalities:
            text_token = self.text_proj(masked_mean(text, text_len))
        else:
            text_token = torch.zeros(
                text.size(0), self.text_proj.out_features,
                device=text.device, dtype=text.dtype)
        # Raw mel power can reach thousands; log1p puts it on a
        # scale a small CNN can use. Clamp guards against any
        # negative values from float noise.
        if "audio" in self.modalities:
            audio = torch.log1p(audio.clamp(min=0))
            audio_token = self.audio_proj(
                masked_mean(self.audio_cnn(audio), spec_len))
        else:
            audio_token = torch.zeros(
                text.size(0), self.audio_proj.out_features,
                device=text.device, dtype=text.dtype)
        if "vision" in self.modalities:
            vision_token = self.vision_proj(
                masked_mean(self.vision_cnn(vision), imgs_len))
        else:
            vision_token = torch.zeros(
                text.size(0), self.vision_proj.out_features,
                device=text.device, dtype=text.dtype)
        # Under autocast a projected token is float16 while a zeroed
        # excluded token is float32, so I cast to one dtype before
        # stacking rather than relying on promotion.
        token_list = [text_token, audio_token, vision_token]
        dtype = token_list[
            ("text", "audio", "vision").index(self.modalities[0])].dtype
        tokens = torch.stack(
            [t.to(dtype) for t in token_list], dim=1)
        tokens = self.token_norm(tokens) + self.mod_emb[None, :, :]
        # Excluded modalities are zeroed outright, embedding and
        # all, the same end state modality dropout produces. The
        # fusion sees an empty slot, not a learned constant that
        # could carry information of its own.
        for i, name in enumerate(("text", "audio", "vision")):
            if name not in self.modalities:
                tokens = tokens.clone()
                tokens[:, i, :] = 0
        tokens = self._modality_dropout(tokens)
        cls = self.cls_token.expand(text.size(0), -1, -1)
        x = torch.cat([cls, tokens], dim=1)
        out = self.transformer(x)
        return self.mlp(out[:, 0, :])

    def forward_batch(self, batch):
        return self.forward(
            batch["text"], batch["audio"], batch["vision"],
            batch["text_len"], batch["spec_len"], batch["imgs_len"])


def count_parameters(model):
    return sum(p.numel() for p in model.parameters()
               if p.requires_grad)
