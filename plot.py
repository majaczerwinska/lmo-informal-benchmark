import pandas as pd
import os

from visualization import plot_gamma_benchmarks

def main():
    data_file = "attempt_lmo_simulation_results.csv.gz"
    
    if not os.path.exists(data_file):
        print(f"[ERROR] Could not find '{data_file}'. Did you run the main simulation script first?")
        return

    print(f"Loading cached simulation dataset from '{data_file}'...")
    # Pandas unzips the file automatically on the fly
    df_master = pd.read_csv(data_file)
    
    print(f"Dataset successfully loaded! Total data points: {len(df_master):,}")
    print("Regenerating visualization layouts...")

    # --- TRIGGER REPLOTS HERE ---
    
    # 1. Standard benchmark plots
    plot_gamma_benchmarks(df_master, "appendix", False)
    
    print("[SUCCESS] All charts have been regenerated successfully!")

if __name__ == "__main__":
    main()