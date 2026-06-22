from rdkit.Chem.Draw import rdMolDraw2D
import matplotlib.cm as cm
import matplotlib.colors as mcolors


def draw_attention_on_molecule(mol, atom_importance, out_path):
    # atom_importance: list of floats, one per atom, already 0-1 normalized
    norm = mcolors.Normalize(vmin=min(atom_importance), vmax=max(atom_importance))
    cmap = cm.get_cmap("Reds")

    colors = {}
    for idx, val in enumerate(atom_importance):
        r, g, b, _ = cmap(norm(val))
        colors[idx] = (r, g, b)

    highlight_atoms = list(range(mol.GetNumAtoms()))

    drawer = rdMolDraw2D.MolDraw2DCairo(700, 700)
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, mol,
        highlightAtoms=highlight_atoms,
        highlightAtomColors=colors,
    )
    drawer.FinishDrawing()
    with open(out_path, "wb") as f:
        f.write(drawer.GetDrawingText())
