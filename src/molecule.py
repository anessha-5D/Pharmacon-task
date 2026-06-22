import torch
from rdkit import Chem

ELEMENTS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H"]

def atom_features(atom):
    elem_onehot = [1.0 if atom.GetSymbol() == e else 0.0 for e in ELEMENTS]
    extra = [
        atom.GetDegree() / 4.0,
        atom.GetFormalCharge(),
        1.0 if atom.GetIsAromatic() else 0.0,
    ]
    return elem_onehot + extra


def smiles_to_atom_seq(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"couldn't parse smiles: {smiles}")
    mol = Chem.AddHs(mol)  # include explicit H so the seq has more than just heavy atoms... actually keep it heavy-atom only, see below
    mol = Chem.RemoveHs(mol)

    feats = [atom_features(a) for a in mol.GetAtoms()]
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    x = torch.tensor(feats, dtype=torch.float32)
    return mol, x, symbols
