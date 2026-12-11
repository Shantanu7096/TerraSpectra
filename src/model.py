import torch
import torch.nn as nn
from typing import Tuple

class SpatialSpectralHybridViT(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        reduced_bands: int = 30,
        patch_size: int = 9,
        num_tokens: int = 6,
        embed_dim: int = 64,
        num_heads: int = 4,
        num_transformer_layers: int = 2,
        num_classes: int = 3,
    ):
        super().__init__()
        self.num_tokens = num_tokens

        # 3D-CNN extracts joint spatial-spectral features across patch & bands
        self.conv3d_1 = nn.Sequential(
            nn.Conv3d(in_channels, 12, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(12),
            nn.GELU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
        )
        self.conv3d_2 = nn.Sequential(
            nn.Conv3d(12, 24, kernel_size=(3, 3, 3), padding=1),
            nn.BatchNorm3d(24),
            nn.GELU(),
            nn.AdaptiveAvgPool3d((num_tokens, 2, 2)),  # Preserves spectral sequence as tokens
        )

        token_feature_dim = 24 * 2 * 2
        self.token_projection = nn.Linear(token_feature_dim, embed_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_tokens + 1, embed_dim) * 0.02)

        # Multi-Head Self-Attention Encoder (Week 3 ViT Core)
        self.attn_layer = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(embed_dim * 2, embed_dim),
        )
        self.norm2 = nn.LayerNorm(embed_dim)

        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(32, num_classes),
        )

    def forward_with_attention(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (Batch, 1, Bands, H, W)
        b = x.size(0)
        feat = self.conv3d_1(x)
        feat = self.conv3d_2(feat)  # (Batch, 24, num_tokens, 2, 2)

        # Rearrange into spectral sequence tokens: (Batch, num_tokens, 24*2*2)
        tokens = feat.permute(0, 2, 1, 3, 4).contiguous().view(b, self.num_tokens, -1)
        tokens = self.token_projection(tokens)

        cls_tokens = self.cls_token.expand(b, -1, -1)
        seq = torch.cat([cls_tokens, tokens], dim=1) + self.pos_embedding

        # Self-attention across spectral bands
        attn_out, attn_weights = self.attn_layer(seq, seq, seq, need_weights=True)
        seq = self.norm1(seq + attn_out)
        seq = self.norm2(seq + self.ffn(seq))

        logits = self.classifier(seq[:, 0])
        return logits, attn_weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_attention(x)
        return logits