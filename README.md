# Attention Is All You Need - applied to molecular SMILES

Implementation of the Transformer encoder (multi-head self-attention + positional encoding + feedforward block) from Vaswani et al. 2017, applied to drug molecules parsed from SMILES strings using RDKit. See PAPER_NOTES.md for what the paper is actually doing and why I implemented it this way.

## Why molecules and not NLP
Replicating the paper's actual result (BLEU score on WMT translation) would need weeks of GPU training which isn't realistic. Instead I verified the core mechanism - multi-head self-attention - works correctly, and applied it to something directly relevant to my Pharmacon proposal: treating a drug's atoms as a sequence and visualizing which atoms the attention mechanism focuses on. This is basically the interpretability layer the proposal describes.

## Files
```
PAPER_NOTES.md
README.md
src/
  attention.py   - scaled dot-product attention + multi-head attention
  positional.py  - sinusoidal positional encoding (eq 9/10 from paper)
  encoder.py     - one full encoder layer (attention + add&norm + FF + add&norm)
  molecule.py    - SMILES parsing with RDKit, atom featurization
  visualize.py   - draws the molecule with per-atom attention as a color heatmap
  run.py         - runs everything on aspirin, warfarin, ibuprofen
results/
  aspirin_attention.png
  warfarin_attention.png
  ibuprofen_attention.png
```

## Setup
```
pip install torch rdkit matplotlib
```

## Run
```
cd src
python run.py
```

Prints per-atom attention importance scores and saves visualizations to results/.

## What the output shows
Darker red = higher attention weight received by that atom, averaged across all heads and query positions. The model highlights atoms that other atoms collectively "pay attention to" most, which in a trained DDI model would correspond to pharmacophore-relevant substructures. Here the weights are random-initialized (since there's no training task) - the point is that the attention pipeline runs correctly and produces valid, visualizable output.

The sanity check I can verify directly: all attention row sums = 1.0 (softmax is valid), and the positional encodings match the paper's formula exactly.
