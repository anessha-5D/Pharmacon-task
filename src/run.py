import torch
import torch.nn as nn
import sys

from molecule import smiles_to_atom_seq
from positional import positional_encoding
from encoder import EncoderLayer
from visualize import draw_attention_on_molecule

# a few drugs to try, picked because they're small/common and relevant
# to DDI-type work. aspirin first since it's simple to sanity check by eye.
DRUGS = {
    "aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
    "warfarin": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
}

D_MODEL = 32
N_HEADS = 4


def run_one(name, smiles):
    print(f"\n--- {name} ({smiles}) ---")
    mol, x, symbols = smiles_to_atom_seq(smiles)
    n_atoms = x.shape[0]
    print(f"atoms: {n_atoms}  raw feature dim: {x.shape[1]}")

    in_proj = nn.Linear(x.shape[1], D_MODEL)
    x_proj = in_proj(x)  

    pe = positional_encoding(n_atoms, D_MODEL)
    x_proj = x_proj + pe

    x_proj = x_proj.unsqueeze(0)  # add batch dim -> (1, N, d_model)

    layer = EncoderLayer(D_MODEL, N_HEADS)
    out, weights = layer(x_proj)
    # weights: (1, heads, N, N)

    # sanity check - softmax rows should sum to ~1
    row_sums = weights[0, 0].sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-4), "attention rows don't sum to 1, something's wrong"
    print("attention row sums check passed (softmax is valid)")

    # average attention received by each atom, across heads and across
    # all query positions - higher = more atoms "pay attention" to it
    avg_weights = weights[0].mean(dim=0)        # (N, N), avg over heads
    importance = avg_weights.mean(dim=0)         # (N,), avg over queries
    importance = importance.tolist()
    imin, imax = min(importance), max(importance)
    importance_norm = [(v - imin) / (imax - imin + 1e-9) for v in importance]

    for sym, imp in zip(symbols, importance_norm):
        print(f"  atom {sym:2s}  importance {imp:.3f}")

    out_path = f"../results/{name}_attention.png"
    draw_attention_on_molecule(mol, importance_norm, out_path)
    print(f"saved visualization to {out_path}")


def main():
    for name, smiles in DRUGS.items():
        run_one(name, smiles)


if __name__ == "__main__":
    main()
