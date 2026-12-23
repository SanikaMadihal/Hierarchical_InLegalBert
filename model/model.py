"""
HierarchicalInLegalBERT — Inference-only model definition.
Architecture is IDENTICAL to training (train_legal.py) to ensure state_dict compatibility.
"""

import torch
import torch.nn as nn


# Training config values that are baked into the saved weights.
# These MUST match the values used during training.
MODEL_CONFIG = {
    "base_model_name": "law-ai/InLegalBERT",
    "max_chunks": 16,
    "num_labels": 2,
    "dropout": 0.3,
}


class HierarchicalInLegalBERT(nn.Module):
    """
    Hierarchical legal document classifier.

    Pipeline:
        1. Each text chunk → InLegalBERT encoder → [CLS] embedding
        2. Chunk embeddings + positional embeddings
        3. Multi-head self-attention across chunks
        4. Mean + Max pooling → document vector
        5. Linear classifier → 2 classes (Reject / Accept)
    """

    def __init__(self, base_model, num_labels: int = 2, dropout: float = 0.3):
        super().__init__()
        self.encoder = base_model
        self.hidden_size = base_model.config.hidden_size

        # Positional embedding for chunk positions (max_chunks = 16)
        self.chunk_pos_embed = nn.Embedding(
            MODEL_CONFIG["max_chunks"], self.hidden_size
        )

        # Inter-chunk multi-head attention
        self.chunk_attn = nn.MultiheadAttention(
            embed_dim=self.hidden_size,
            num_heads=8,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(self.hidden_size)
        self.dropout = nn.Dropout(dropout)

        # Classifier: input = avg_pool ∥ max_pool  →  hidden_size * 2
        self.classifier = nn.Linear(self.hidden_size * 2, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        """
        Args:
            input_ids:      (batch, num_chunks, seq_len)
            attention_mask:  (batch, num_chunks, seq_len)
        Returns:
            logits:          (batch, num_labels)
        """
        batch_size, num_chunks, seq_len = input_ids.size()

        # Flatten chunks for the encoder
        flat_input = input_ids.view(-1, seq_len)
        flat_mask = attention_mask.view(-1, seq_len)

        # Encode each chunk, take [CLS] token output
        outputs = self.encoder(input_ids=flat_input, attention_mask=flat_mask)
        chunk_embeds = outputs.last_hidden_state[:, 0, :]  # (batch*chunks, hidden)
        chunk_embeds = chunk_embeds.view(batch_size, num_chunks, self.hidden_size)

        # Add positional embeddings
        positions = (
            torch.arange(num_chunks, device=input_ids.device)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        chunk_embeds = chunk_embeds + self.chunk_pos_embed(positions)

        # Self-attention over chunks + residual + norm
        attn_out, _ = self.chunk_attn(chunk_embeds, chunk_embeds, chunk_embeds)
        refined_chunks = self.attn_norm(chunk_embeds + attn_out)

        # Dual pooling
        avg_pool = refined_chunks.mean(dim=1)
        max_pool, _ = refined_chunks.max(dim=1)
        doc_embed = torch.cat([avg_pool, max_pool], dim=1)

        return self.classifier(self.dropout(doc_embed))
