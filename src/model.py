from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, logging as transformers_logging


transformers_logging.set_verbosity_error()


def masked_mean(tensor: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    mask = mask.to(dtype=tensor.dtype)
    masked_tensor = tensor * mask.unsqueeze(-1)
    denom = mask.sum(dim=dim, keepdim=True).clamp_min(1.0)
    return masked_tensor.sum(dim=dim) / denom


class GraphConvLayer(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features: torch.Tensor, adjacency: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        adjacency = adjacency.to(dtype=features.dtype)
        degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
        norm_adj = adjacency / degree
        output = torch.bmm(norm_adj, features)
        output = self.linear(self.dropout(output))
        output = F.relu(output)
        return output * node_mask.unsqueeze(-1).to(dtype=output.dtype)


class SyntaxAwareIntentModel(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        num_labels: int,
        graph_hidden_size: int = 256,
        num_graph_layers: int = 2,
        dropout: float = 0.1,
        use_reject_head: bool = False,
        use_graph: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name)
        hidden_size = self.encoder.config.hidden_size
        self.use_reject_head = use_reject_head
        self.use_graph = use_graph

        self.graph_layers = nn.ModuleList()
        if self.use_graph:
            layers: List[nn.Module] = []
            graph_input = hidden_size
            for _ in range(num_graph_layers):
                layers.append(GraphConvLayer(graph_input, graph_hidden_size, dropout=dropout))
                graph_input = graph_hidden_size
            self.graph_layers = nn.ModuleList(layers)
            self.fusion = nn.Sequential(
                nn.Linear(hidden_size + graph_hidden_size, hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        else:
            self.fusion = nn.Sequential(
                nn.Dropout(dropout),
            )
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.reject_head = nn.Linear(hidden_size, 1) if use_reject_head else None

    def _pool_words(
        self, token_embeddings: torch.Tensor, word_ids_batch: Sequence[Sequence[Optional[int]]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        word_embeddings: List[torch.Tensor] = []
        hidden_size = token_embeddings.size(-1)

        for sample_index, word_ids in enumerate(word_ids_batch):
            sample_embeddings = token_embeddings[sample_index]
            grouped: List[torch.Tensor] = []
            valid_ids = [word_id for word_id in word_ids if word_id is not None]
            max_word_id = max(valid_ids) if valid_ids else -1
            for word_id in range(max_word_id + 1):
                token_positions = [index for index, current_id in enumerate(word_ids) if current_id == word_id]
                if not token_positions:
                    continue
                grouped.append(sample_embeddings[token_positions].mean(dim=0))

            if grouped:
                word_embeddings.append(torch.stack(grouped, dim=0))
            else:
                word_embeddings.append(sample_embeddings[:1])

        max_nodes = max(embedding.size(0) for embedding in word_embeddings)
        padded = token_embeddings.new_zeros((len(word_embeddings), max_nodes, hidden_size))
        mask = token_embeddings.new_zeros((len(word_embeddings), max_nodes), dtype=torch.bool)

        for row, embedding in enumerate(word_embeddings):
            length = embedding.size(0)
            padded[row, :length] = embedding
            mask[row, :length] = True

        return padded, mask

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        word_ids_batch: Sequence[Sequence[Optional[int]]],
        adjacency: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> dict:
        encoder_output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embeddings = encoder_output.last_hidden_state
        cls_embedding = token_embeddings[:, 0, :]

        if not self.use_graph:
            fused = self.fusion(cls_embedding)
            logits = self.classifier(fused)
            output = {"logits": logits}
            if self.reject_head is not None:
                output["reject_logit"] = self.reject_head(fused).squeeze(-1)
            return output

        word_embeddings, inferred_mask = self._pool_words(token_embeddings, word_ids_batch)
        if inferred_mask.shape != node_mask.shape:
            node_mask = inferred_mask

        graph_features = word_embeddings
        for layer in self.graph_layers:
            graph_features = layer(graph_features, adjacency, node_mask)
        graph_embedding = masked_mean(graph_features, node_mask, dim=1)

        fused = torch.cat([cls_embedding, graph_embedding], dim=-1)
        fused = self.fusion(fused)
        logits = self.classifier(fused)

        output = {"logits": logits}
        if self.reject_head is not None:
            output["reject_logit"] = self.reject_head(fused).squeeze(-1)
        return output
