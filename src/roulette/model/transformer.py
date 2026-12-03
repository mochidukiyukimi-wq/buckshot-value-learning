import torch
from torch import nn
from torch.nn import functional as F

from .encoding import FEATURE_SCHEMA, ITEM_COLUMNS, FeatureEncoder


class EncoderBlock(nn.Module):
    def __init__(self, width: int, heads: int, ffn_width: int):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv_projection = nn.Linear(width, 3 * width)
        self.attention_output = nn.Linear(width, width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, ffn_width), nn.GELU(), nn.Linear(ffn_width, width)
        )

    def forward(
        self, tokens: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        batch, length, width = tokens.shape
        projected = self.qkv_projection(self.attention_norm(tokens))
        query, key, value = projected.reshape(
            batch, length, 3, self.heads, width // self.heads
        ).permute(2, 0, 3, 1, 4)
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False
        )
        attended = attended.transpose(1, 2).reshape(batch, length, width)
        tokens = tokens + self.attention_output(attended)
        return tokens + self.ffn(self.ffn_norm(tokens))


class ValueTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mask_empty_items = bool(getattr(config, "mask_empty_items", False))
        self.encoder = FeatureEncoder(config.width)
        self.blocks = nn.ModuleList(
            EncoderBlock(config.width, config.heads, config.ffn_width)
            for _ in range(config.layers)
        )
        self.output_norm = nn.LayerNorm(config.width)
        self.value_head = nn.Linear(config.width, config.support_points)

    def forward(
        self, tokens: torch.Tensor, attn_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        for block in self.blocks:
            tokens = block(tokens, attn_mask=attn_mask)
        global_representation = self.output_norm(
            tokens[:, FEATURE_SCHEMA.global_token_index]
        )
        return self.value_head(global_representation.float()).float()

    def build_attention_mask(self, features: torch.Tensor) -> torch.Tensor | None:
        if not self.mask_empty_items:
            return None
        batch = features.shape[0]
        prefix_count = FEATURE_SCHEMA.token_count - FEATURE_SCHEMA.item_features.count
        prefix_mask = torch.ones(
            (batch, prefix_count), dtype=torch.bool, device=features.device
        )
        item_mask = features[:, ITEM_COLUMNS].long() != FEATURE_SCHEMA.empty_item_id
        # Broadcast across heads and queries so empty item slots cannot receive attention mass.
        return torch.cat((prefix_mask, item_mask), dim=1)[:, None, None, :]

    def predict_logits(self, features: torch.Tensor) -> torch.Tensor:
        return self(
            self.encoder(features), attn_mask=self.build_attention_mask(features)
        )


def build_model(config) -> ValueTransformer:
    return ValueTransformer(config)
