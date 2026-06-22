# Paper Notes

Paper: "Attention Is All You Need" - Vaswani et al. (2017)
Link: https://arxiv.org/abs/1706.03762

## Central claim
You don't need RNNs or convolutions to model sequences - attention alone is enough. The Transformer architecture uses stacked multi-head self-attention layers to process the entire sequence in parallel (unlike RNNs which process token by token), which is both faster and better at capturing long-range dependencies. Main result: state of the art BLEU score on WMT English-German/French translation at the time.

## Core architecture (what I implemented)
The paper has two main blocks - an encoder and a decoder. I implemented the encoder side since that's the relevant part for molecular representation (you want to encode a molecule, not generate one).

The key operation is **multi-head self-attention**:
- The input sequence (atoms, or tokens) gets projected into Q, K, V matrices
- Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V  -- eq (1) in the paper
- Multiple attention heads run in parallel, each learning to attend to different aspects of the input, then their outputs get concatenated and projected back
- After attention: add & norm, then a position-wise feedforward layer, then add & norm again

Since attention has no built-in notion of order, the paper adds sinusoidal positional encodings to the input embeddings (eq 9/10) so the model knows which position each token is at.

## Applying it to molecules (extension to the paper)
Instead of word tokens, I use atoms parsed from a drug's SMILES string via RDKit. Each atom is featurized with element one-hot + degree + aromaticity. The encoder then computes self-attention over this atom sequence - which atom "attends to" which other atom - and I visualize that as a heatmap on the molecular structure. This is the core mechanism behind interpretability in DDI models (my Pharmacon proposal), where you want to know *which atoms* drive an interaction score, not just what the score is.

## Dataset / metric
The paper's original metric is BLEU score on WMT translation benchmarks - not something I can replicate here without weeks of GPU training. Instead I verified:
- The attention weight matrix is valid (rows sum to 1.0 after softmax) ✓
- Positional encodings match the paper's formula ✓
- The architecture dimensions match section 3 (d_model, n_heads, d_ff, d_k = d_model/n_heads) ✓
- The model produces interpretable per-atom attention maps on real drug molecules ✓
