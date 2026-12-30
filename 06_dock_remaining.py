import pandas as pd
import os
import subprocess
import time
import glob
from rdkit import Chem
from rdkit.Chem import AllChem, rdmolops
from meeko import MoleculePreparation
from concurrent.futures import ThreadPoolExecutor

# Patch for older RDKit
if not hasattr(Chem.Mol, 'HasQuery'):
    Chem.Mol.HasQuery = lambda self: False

# Paths
TOP100_PATH = r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data\TOP100_ML_PREDICTIONS.csv"
OUTPUT_DIR = r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data"
VINA_EXE = r"C:\Users\khush\.gemini\antigravity\scratch\HIV_Project\vina.exe"
RECEPTOR = r"C:\Users\khush\.gemini\antigravity\scratch\HIV_Project\data\receptor.pdbqt"

# Folders
LIGAND_DIR = os.path.join(OUTPUT_DIR, "3D_Ligands")
LOG_DIR = os.path.join(OUTPUT_DIR, "Docking_Logs")
os.makedirs(LIGAND_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Grid Box
GRID = {'cx': 45.3, 'cy': 46.2, 'cz': -3.1, 'sx': 22.0, 'sy': 22.0, 'sz': 22.0}

def dock_one(row):
    ligand_id = row['compound_id']
    smiles = row['smiles']
    
    out_pdbqt = os.path.join(LIGAND_DIR, f"{ligand_id}_out.pdbqt")
    
    # Skip if already successfully docked
    if os.path.exists(out_pdbqt):
        with open(out_pdbqt, 'r') as f:
            for line in f:
                if "REMARK VINA RESULT:" in line:
                    score = float(line.split()[3])
                    return {'id': ligand_id, 'Status': 'Already Docked', 'Score': score}
    
    try:
        # Prepare
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: return {'id': ligand_id, 'Status': 'Invalid SMILES', 'Score': None}
        frags = rdmolops.GetMolFrags(mol, asMols=True)
        if len(frags) > 1: mol = max(frags, key=lambda x: x.GetNumAtoms())
        mol = Chem.AddHs(mol)
        if AllChem.EmbedMolecule(mol, AllChem.ETKDG()) != 0:
            if AllChem.EmbedMolecule(mol, randomSeed=42) != 0: return {'id': ligand_id, 'Status': '3D Fail', 'Score': None}
        AllChem.MMFFOptimizeMolecule(mol)
        
        preparer = MoleculePreparation()
        preparer.prepare(mol)
        pdbqt_path = os.path.join(LIGAND_DIR, f"{ligand_id}.pdbqt")
        with open(pdbqt_path, 'w') as f:
            f.write(preparer.write_pdbqt_string())
        
        # Dock without timeout
        log_path = os.path.join(LOG_DIR, f"{ligand_id}_run2.log")
        cmd = [
            VINA_EXE, "--receptor", RECEPTOR, "--ligand", pdbqt_path,
            "--center_x", str(GRID['cx']), "--center_y", str(GRID['cy']), "--center_z", str(GRID['cz']),
            "--size_x", str(GRID['sx']), "--size_y", str(GRID['sy']), "--size_z", str(GRID['sz']),
            "--out", out_pdbqt, "--exhaustiveness", "1", "--cpu", "1"
        ]
        
        with open(log_path, 'w') as log_f:
            subprocess.run(cmd, stdout=log_f, stderr=log_f) # No timeout
        
        # Parse
        score = None
        if os.path.exists(out_pdbqt):
            with open(out_pdbqt, 'r') as f:
                for line in f:
                    if "REMARK VINA RESULT:" in line:
                        score = float(line.split()[3])
                        break
        return {'id': ligand_id, 'Status': 'Success' if score else 'Docking Failed', 'Score': score}
    except Exception as e:
        return {'id': ligand_id, 'Status': f'Error', 'Score': None}

# Execute
top100 = pd.read_csv(TOP100_PATH)
data_list = [row for _, row in top100.iterrows()]

# Check how many remain
existing = len(glob.glob(os.path.join(LIGAND_DIR, "*_out.pdbqt")))
print(f"Found {existing} already docked compounds. Preparing to dock the rest without timeout...")

start_time = time.time()
results = []

# Use fewer threads to avoid overwhelming CPU for long-running complex molecules
with ThreadPoolExecutor(max_workers=4) as executor:
    futures = [executor.submit(dock_one, row) for row in data_list]
    for i, future in enumerate(futures):
        res = future.result()
        results.append({'compound_id': res['id'], 'Status': res['Status'], 'Score': res['Score']})
        if res['Status'] != 'Already Docked':
            print(f"[{i+1}/100] {res['id']}: {res['Status']} ({res['Score'] if res['Score'] else ''})")

# Save
res_df = pd.DataFrame(results)
final_df = top100.merge(res_df[['compound_id', 'Score']], on='compound_id', how='left')
final_df.rename(columns={'Score': 'Docking_Affinity_kcal_mol'}, inplace=True)
final_df.to_csv(os.path.join(OUTPUT_DIR, "FINAL_DOCKING_REPORT_CONSIDERED.csv"), index=False)

# Get Top 10
top10 = final_df.dropna(subset=['Docking_Affinity_kcal_mol']).sort_values('Docking_Affinity_kcal_mol').head(10)
top10.to_csv(os.path.join(OUTPUT_DIR, "TOP10_BEST_INHIBITORS.csv"), index=False)

print(f"\n--- Docking Run 2 Complete in {(time.time()-start_time)/60:.2f} min ---")
print(f"Updated: FINAL_DOCKING_REPORT_CONSIDERED.csv")
print(f"Updated: TOP10_BEST_INHIBITORS.csv")
