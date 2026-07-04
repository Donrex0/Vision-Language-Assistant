import torch
import torch.nn as nn
from models.decoder import TransformerCaptionDecoder

class VisionLanguageModel(nn.Module):
    def __init__(self, vision_backbone, vocab_size, proj_dim=512, decoder_kwargs=None):
        super().__init__()
        self.vision = vision_backbone  # existing pretrained ViT/CNN feature extractor
        # try to infer backbone output dim
        vision_feat_dim = getattr(vision_backbone, 'out_dim', None)
        if vision_feat_dim is None:
            # if the backbone exposes a feature dimension attribute name differently, change accordingly
            vision_feat_dim = getattr(vision_backbone, 'embed_dim', None)
        if vision_feat_dim is None:
            # fallback: assume 768
            vision_feat_dim = 768
        self.image_proj = nn.Linear(vision_feat_dim, proj_dim)
        decoder_kwargs = decoder_kwargs or {}
        self.decoder = TransformerCaptionDecoder(vocab_size=vocab_size, d_model=proj_dim, **decoder_kwargs)

    def forward(self, images, tgt_tokens=None, tgt_mask=None):
        """
        images -> image features -> memory -> decode (if tgt_tokens provided)
        """
        feats = self.vision(images)
        # adapt common backbone outputs
        # if backbone returns a tuple (features, ...), try first element
        if isinstance(feats, tuple):
            feats = feats[0]
        # If feats is (batch, feat_dim) convert to (batch, 1, feat_dim)
        if feats.dim() == 2:
            feats = feats.unsqueeze(1)
        memory = self.image_proj(feats)  # (batch, src_len, proj_dim)
        if tgt_tokens is None:
            return memory
        logits = self.decoder(tgt_tokens=tgt_tokens, memory=memory, tgt_mask=tgt_mask)
        return logits
