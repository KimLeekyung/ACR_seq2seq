from torch import nn
from base.transformer_layers import PositionalEmbedding, TransformerLayer

class ChordTE_embedding(nn.Module):
    def __init__(
        self,
        d_src,
        d_emb,
        n_layers,
        n_head,
        d_k,
        d_v,
        d_model,
        d_inner,
        dropout,
        attn_dropout,
        conv_kernel,
        max_len,
        d_out,
        use_rel_pos=False,
        n_output_layers = 1
    ):
        super(ChordTE_embedding, self).__init__()
        self.input_layer_norm = nn.LayerNorm(d_src, eps=1e-6)
        self.src_emb = nn.Linear(d_src, d_emb)
        self.position_emb = PositionalEmbedding(d_emb, n_position=max_len)
        self.emb_layer_norm = nn.LayerNorm(d_emb, eps=1e-6)
        self.dropout = nn.Dropout(p=dropout)
        self.layer_stack = nn.ModuleList(
            [
                TransformerLayer(
                    d_model,
                    d_inner,
                    n_head,
                    d_k,
                    d_v,
                    conv_kernel=conv_kernel,
                    max_len=max_len,
                    dropout=dropout,
                    attn_dropout=attn_dropout,
                    causal=False,
                    use_rel_pos=use_rel_pos,
                )
                for _ in range(n_layers)
            ]
        )
        
        self.output_layers = nn.ModuleList(
                [nn.Linear(d_model, d_out)] + [nn.Linear(d_out, d_out)] * (n_output_layers - 1)
            )

    def forward(self, x):
        enc_output = self.src_emb(self.input_layer_norm(x))
        enc_output += self.position_emb(enc_output)
        enc_output = self.dropout(self.emb_layer_norm(enc_output))

        for enc_layer in self.layer_stack:
            enc_output, _ = enc_layer(enc_output)

        for output_layer in self.output_layers:
            enc_output = output_layer(enc_output)

        return {"logits": enc_output}