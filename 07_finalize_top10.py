import pandas as pd

df = pd.read_csv(r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data\FINAL_DOCKING_REPORT_CONSIDERED.csv")
top10 = df.dropna(subset=["Docking_Affinity_kcal_mol"]).sort_values("Docking_Affinity_kcal_mol").head(10)
top10.to_csv(r"C:\Users\khush\OneDrive\Desktop\HIV\HIV Project complete data\TOP10_BEST_INHIBITORS.csv", index=False)

print(f"Total docked: {df['Docking_Affinity_kcal_mol'].notna().sum()}/100")
print("TOP10_BEST_INHIBITORS.csv saved!")
print("")
print("Rank | Compound      | ML pIC50 | Vina Score")
for rank, (_, row) in enumerate(top10.iterrows(), 1):
    print(f"{rank:4} | {row['compound_id']:13} | {row['ML_Predicted_pIC50']:.2f}     | {row['Docking_Affinity_kcal_mol']} kcal/mol")
