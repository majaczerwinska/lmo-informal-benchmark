import gc
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from tqdm import tqdm, trange
import os
from sklearn.metrics import accuracy_score, log_loss

# Internal imports from your project    
from DGP2 import DGP2
from logistic import logistic_regression
from visualization import (
    plot_probability_compression,
    plot_gamma_benchmarks
)

summary_dir = "summaries"
os.makedirs(summary_dir, exist_ok=True)

# 1: dim X, 2: dim U, 3: correlation X and U, 4: true gamma strength
test_cases = [
    [5, 1, "uncorrelated", 8],   #0
    [5, 1, "uncorrelated", 16],  #1
    [5, 1, "uncorrelated", 4],   #2
    [5, 1, "low", 8],            #3
    [5, 1, "low", 16],           #4
    [5, 1, "low", 4],            #5
    [5, 1, "high", 8],           #6
    [5, 1, "high", 16],          #7
    [5, 1, "high", 4],           #8
    [5, 1, "uncorrelated", 8],   #9  - Skewed importance
    [5, 1, "uncorrelated", 16],  #10 - Skewed importance
    [5, 1, "uncorrelated", 4],   #11 - Skewed importance
    [5, 1, "low", 8],            #12 - Skewed importance
    [5, 1, "low", 16],           #13 - Skewed importance
    [5, 1, "low", 4],            #14 - Skewed importance
    [5, 1, "high", 8],           #15 - Skewed importance
    [5, 1, "high", 16],          #16 - Skewed importance
    [5, 1, "high", 4],           #17 - Skewed importance
    # [10, 1, "uncorrelated", 8],
    # [10, 1, "uncorrelated", 16],
    # [10, 1, "uncorrelated", 4],
]


def compute_gamma_for_combo(combo, data, full_odds, current_folds, num_features):
    curr_features = [k for k in range(num_features) if k not in combo]
    labels = data['T'].values
    
    E_hat_without_i, f_s = logistic_regression(data.iloc[:, curr_features].values, labels, current_folds)
    E_hat_without_i = np.clip(E_hat_without_i, 1e-15, 1 - 1e-15)

    # --- NEW: Calculate accuracy ---
    predictions = (E_hat_without_i >= 0.5).astype(int)
    val_accuracy = accuracy_score(labels, predictions)
    val_error = log_loss(labels, E_hat_without_i)
    # ---------------------------------------

    Ratios = full_odds / (E_hat_without_i / (1 - E_hat_without_i))
    gamma_val = max(np.max(Ratios), 1 / np.min(Ratios))
    
    combo_label = "+".join(f"X.{k}" for k in combo)
    min_prob = np.min(E_hat_without_i)
    max_prob = np.max(E_hat_without_i)
    dropped_count = str(len(combo))
    
    # Return val_error alongside your other metrics
    return gamma_val, f_s, combo_label, min_prob, max_prob, dropped_count, val_accuracy, val_error


def run_single_mc_iteration(logical_idx, seed, n, case, case_params):
    """
    Executes a single standalone Monte Carlo simulation run sequentially.
    """
    num_features, num_hidden, correlation, gamma_star = case_params
    
    # Initialize DGP with a dedicated deterministic seed
    dgp = DGP2(n, num_features, num_hidden, correlation, gamma_star, seed)

    # Modify feature weights if targeting a skewed setup
    if 9 <= case < 18:
        dgp.modify_feature_importance()

    data, emp_gamma, _ = dgp.generate_data()

    # Safety check for class separation issues (edge case condition)
    if len(np.unique(data['T'])) < 2: 
        return None

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    current_folds = list(kf.split(data))

    E_hat, _ = logistic_regression(data.iloc[:, :dgp.num_features].values, data['T'].values, current_folds)
    E_hat = np.clip(E_hat, 1e-15, 1 - 1e-15)
    full_odds = E_hat / (1 - E_hat)

    # --- CALCULATE FULL MODEL METRICS ONCE ---
    labels = data['T'].values
    full_predictions = (E_hat >= 0.5).astype(int)
    full_accuracy = accuracy_score(labels, full_predictions)
    full_error = log_loss(labels, E_hat)

    # Local storage pools for this specific iteration
    mc_start_probs = {
        "n": n, 
        "min": np.min(E_hat), 
        "max": np.max(E_hat),
        "Dropped_Count": "0 (Full Model)"
    }
    
    mc_later_probs = []
    mc_all_results = []
    max_gamma_this_run = 0.0
    total_f_s = 0

    # Evaluate feature drops
    for i in range(dgp.num_features - 1):
        combos = list(combinations(range(dgp.num_features), i + 1))
        for combo in combos:
            gamma_res, f_s, combo_label, min_p, max_p, drop_cnt, val_accuracy, val_error = compute_gamma_for_combo(
                combo, data, full_odds, current_folds, dgp.num_features
            )
            total_f_s += f_s
            
            mc_later_probs.append({
                "n": n, "min": min_p, "max": max_p, "Dropped_Count": drop_cnt
            })
            
            mc_all_results.append({
                'Case': case,
                'Sample_Size': n,
                'MC_Iteration': logical_idx,  # Retains clean 0-19 sequence order
                'Dropped_Covariates': combo_label,
                'Estimated_Gamma': gamma_res,
                'Empirical_Gamma': emp_gamma,
                'Validation_Accuracy': val_accuracy,
                'Validation_Error': val_error,
                'Full_Model_Error': full_error,
                'Full_Model_Accuracy': full_accuracy
            })

            if gamma_res > max_gamma_this_run:
                max_gamma_this_run = gamma_res

    return {
        "start_prob": mc_start_probs,
        "later_probs": mc_later_probs,
        "all_results": mc_all_results,
        "max_gamma": max_gamma_this_run,
        "f_s": total_f_s
    }


if __name__ == '__main__':
    folds_skipped = {}
    all_results = []

    for case in trange(len(test_cases), desc="Processing Cases"):
        min_max_start_probs = []
        min_max_later_probs = []
        
        log_filename = os.path.join(summary_dir, f"lmo_summary_{case}.txt")
        with open(log_filename, "w") as f:
            pass

        for n in [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 15000, 20000, 25000, 50000]:
            n_gammas = []
            valid_results_collected = 0
            populations_skipped = 0
            
            # Progress bar tracks verified success count up to 20
            with tqdm(total=20, desc=f"n={n}", leave=False) as pbar:
                while valid_results_collected < 20:
                    
                    # Compute deterministic seed based on current progress + skipped populations
                    current_seed = valid_results_collected + populations_skipped
                    logical_idx = valid_results_collected
                    
                    # RUN SEQUENTIALLY
                    out = run_single_mc_iteration(
                        logical_idx=logical_idx, 
                        seed=current_seed, 
                        n=n, 
                        case=case, 
                        case_params=test_cases[case]
                    )
                    
                    # If the edge case condition fired, skip and increment the skipped counter
                    if out is None:
                        populations_skipped += 1
                        continue
                    
                    # Process successful output
                    min_max_start_probs.append(out["start_prob"])
                    min_max_later_probs.extend(out["later_probs"])
                    all_results.extend(out["all_results"])
                    n_gammas.append(out["max_gamma"])
                    
                    folds_skipped[n] = folds_skipped.get(n, 0) + out["f_s"]
                    
                    valid_results_collected += 1
                    pbar.update(1)
                    
            # Document execution metrics
            summary_line = (
                f"{n:>5}: "
                f"min: {np.min(n_gammas):.4f} | "
                f"med: {np.median(n_gammas):.4f} | "
                f"max: {np.max(n_gammas):.4f}"
            )
            
            with open(log_filename, "a") as f:
                f.write(summary_line + "\n")
                
            gc.collect()  # Flush memory allocations between sample steps

        # Build plots per case
        # plot_probability_compression(min_max_start_probs, min_max_later_probs, case, "")
                     
    df_master = pd.DataFrame(all_results) 

    output_filename = "report_lmo_simulation_results.csv.gz"
    df_master.to_csv(output_filename, index=False, compression="gzip")

    plot_gamma_benchmarks(df_master, "report", True)