import pandas as pd
import os
import glob

# Paths
TOP100_PATH = r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data\TOP100_ML_PREDICTIONS.csv"
OUTPUT_DIR = r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data"
LIGAND_DIR = os.path.join(OUTPUT_DIR, "3D_Ligands")

# 1. Parse ALL existing _out.pdbqt files
print("Searching for all successful docking results...")
results = []
out_files = glob.glob(os.path.join(LIGAND_DIR, "*_out.pdbqt"))

for file_path in out_files:
    c_id = os.path.basename(file_path).replace("_out.pdbqt", "")
    score = None
    try:
        with open(file_path, 'r') as f:
            for line in f:
                if "REMARK VINA RESULT:" in line:
                    score = float(line.split()[3])
                    break
        if score is not None:
            results.append({'compound_id': c_id, 'Docking_Affinity_kcal_mol': score})
    except:
        pass

print(f"Found {len(results)} valid docking scores.")

# 2. Merge with Top 100
top100 = pd.read_csv(TOP100_PATH)
res_df = pd.DataFrame(results)

# Ensure unique compound_id in res_df
res_df = res_df.drop_duplicates(subset='compound_id')

final_df = top100.merge(res_df, on='compound_id', how='left')

# 3. Save Final Consolidated Report
final_df.to_csv(os.path.join(OUTPUT_DIR, "FINAL_DOCKING_REPORT_CONSIDERED.csv"), index=False)
print(f"Final report saved: FINAL_DOCKING_REPORT_CONSIDERED.csv")

# Also save a summary of success vs failed
success_count = final_df['Docking_Affinity_kcal_mol'].notna().sum()
print(f"Summary: {success_count} compounds successfully docked.")
