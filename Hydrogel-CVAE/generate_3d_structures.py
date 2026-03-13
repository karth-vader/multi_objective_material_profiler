import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import os

def generate_3d_pdbs(csv_file="inverse_design_outputs.csv", output_dir="3d_structures"):
    """
    Reads the AI-generated SMILES strings from the inverse design phase
    and uses RDKit's ETKDG algorithm to fold them into biologically accurate
    3D conformations, saving them as PyMOL-ready .PDB files.
    """
    if not os.path.exists(csv_file):
        print(f"Error: {csv_file} not found. Run run_pipeline.py first!")
        return

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load the blueprints
    df = pd.read_csv(csv_file)
    print(f"Found {len(df)} molecules in {csv_file}. Generating 3D coordinates...")

    success_count = 0
    
    # Let's process the top 10 to save time, or all of them if you want!
    for idx, row in df.head(10).iterrows():
        smiles = row['smiles']
        
        # 1. Convert string to RDKit Molecule
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
            
        # 2. Add Hydrogen atoms (Crucial for 3D physics)
        mol = Chem.AddHs(mol)
        
        # 3. Embed in 3D space using ETKDG (Experimental-Torsion Knowledge Distance Geometry)
        # This calculates the realistic 3D folding
        result = AllChem.EmbedMolecule(mol, AllChem.ETKDG())
        
        if result == 0:
            # 4. Optimize the geometry using MMFF94 Force Field (Newtonian physics)
            AllChem.MMFFOptimizeMolecule(mol)
            
            # 5. Save out to a .PDB file!
            filename = os.path.join(output_dir, f"hydrogel_candidate_{idx+1}.pdb")
            Chem.MolToPDBFile(mol, filename)
            print(f"✅ Saved 3D structure: {filename}")
            success_count += 1
        else:
            print(f"❌ Failed to fold molecule {idx+1} into 3D space.")
            
    print(f"\nSuccessfully generated {success_count} top 3D structures!")
    print(f"You can now open the `.pdb` files in the '{output_dir}/' folder directly into PyMOL!")

import subprocess
from rdkit.Chem import rdMolAlign

def compare_conformer_rmsd(pdb1: str, pdb2: str) -> float:
    """
    Computes the Root Mean Square Deviation (RMSD) between the MMFF94 conformer 
    and the xTB conformer to quantify structural geometry divergence.
    """
    mol1 = Chem.MolFromPDBFile(pdb1)
    mol2 = Chem.MolFromPDBFile(pdb2)
    if mol1 is None or mol2 is None: return 0.0
    try:
        return rdMolAlign.AlignMol(mol1, mol2)
    except Exception:
        return float('inf')

def generate_3d_xtb(selfies_list: list, output_dir: str = "3d_structures_xtb"):
    """
    Upgrades 3D generation to GFN2-xTB with ALPB implicit solvation (water).
    Scientific rationale: MMFF94 is parameterized for drug-like small molecules in vacuum. 
    GFN2-xTB is a semi-empirical tight-binding method that accurately captures geometries 
    of complex/non-standard polymers in water, crucial for hydrogels.
    """
    import selfies as sf
    os.makedirs(output_dir, exist_ok=True)
    
    for idx, s in enumerate(selfies_list):
        smiles = sf.decoder(s)
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: continue
        mol = Chem.AddHs(mol)
        
        # ETKDG Starting Geometry
        if AllChem.EmbedMolecule(mol, AllChem.ETKDG()) != 0: continue
        
        # Baseline MMFF94 Export
        AllChem.MMFFOptimizeMolecule(mol)
        base_name = f"hydrogel_candidate_{idx+1}"
        mmff_pdb = os.path.join(output_dir, f"{base_name}_mmff94.pdb")
        Chem.MolToPDBFile(mol, mmff_pdb)
        
        xtb_in = os.path.join(output_dir, f"{base_name}_temp.pdb")
        xtb_out = os.path.join(output_dir, f"{base_name}_xtb.pdb")
        Chem.MolToPDBFile(mol, xtb_in)
        
        try:
            # Call xTB CLI simulating aqueous environment (ALPB water)
            cmd = ["xtb", xtb_in, "--opt", "--gfn", "2", "--alpb", "water", "--chrg", "0", "--uhf", "0"]
            subprocess.run(cmd, cwd=output_dir, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            xtb_opt_file = os.path.join(output_dir, "xtbopt.pdb")
            if os.path.exists(xtb_opt_file):
                os.rename(xtb_opt_file, xtb_out)
                rmsd = compare_conformer_rmsd(mmff_pdb, xtb_out)
                print(f"✅ xTB optimized: {xtb_out} | RMSD to MMFF94: {rmsd:.3f} Å")
            else:
                print(f"⚠️ xTB optimization failed silently for {base_name}. Falling back to MMFF94.")
        except FileNotFoundError:
            print(f"⚠️ xTB CLI not found! Falling back to MMFF94 for {base_name}.")
        except subprocess.CalledProcessError:
            print(f"⚠️ xTB optimization failed for {base_name}. Falling back to MMFF94.")
        finally:
            if os.path.exists(xtb_in): os.remove(xtb_in)
            for f in ['xtbopt.log', 'xtbrestart', 'charges', 'wbo', 'xtbtopo.mol']:
                clean_path = os.path.join(output_dir, f)
                if os.path.exists(clean_path): os.remove(clean_path)

if __name__ == "__main__":
    generate_3d_pdbs()
