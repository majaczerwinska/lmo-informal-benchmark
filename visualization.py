import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import os

def plot_probability_compression(start_probs, later_probs, case, l):
    """
    Plots the distribution of minimum and maximum propensity scores
    broken down by sample size and the number of dropped features.
    """
    # 1. Convert lists of dicts into DataFrames
    df_start = pd.DataFrame(start_probs)
    df_later = pd.DataFrame(later_probs)

    # Combine into a single tidy DataFrame
    df_all = pd.concat([df_start, df_later], axis=0).reset_index(drop=True)

    # 2. Set up a side-by-side plot layout
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharex=True)
    sns.set_theme(style="whitegrid")

    # Order the legend logically: Full Model first, then 1, 2, 3... dropped features
    hue_order = sorted(df_all["Dropped_Count"].unique(), key=lambda x: (0 if "Full" in x else int(x)))
    
    # Use a sequential palette that deepens/shifts as more features are dropped
    color_palette = sns.color_palette("YlOrRd", len(hue_order))
    # Keep the Full Model a neutral contrasting color (like a cool blue)
    color_palette[0] = (0.2, 0.4, 0.6) 

    # --- Left Plot: Minimum Probabilities ---
    sns.boxplot(
        data=df_all,
        x="n",
        y="min",
        hue="Dropped_Count",
        hue_order=hue_order,
        ax=axes[0],
        palette=color_palette,
        fliersize=1.5,
        linewidth=1.2
    )
    axes[0].set_title("Distribution of MINIMUM Propensity Scores", fontsize=12, fontweight='bold')
    axes[0].set_ylabel("Min Propensity Score ($\hat{E}$)", fontsize=11)
    axes[0].set_xlabel("Sample Size ($n$)", fontsize=11)
    axes[0].set_ylim(-0.02, 0.6)  # Focused on the lower half
    axes[0].legend(title="Dropped Features", loc="upper left")

    # --- Right Plot: Maximum Probabilities ---
    sns.boxplot(
        data=df_all,
        x="n",
        y="max",
        hue="Dropped_Count",
        hue_order=hue_order,
        ax=axes[1],
        palette=color_palette,
        fliersize=1.5,
        linewidth=1.2
    )
    axes[1].set_title("Distribution of MAXIMUM Propensity Scores", fontsize=12, fontweight='bold')
    axes[1].set_ylabel("Max Propensity Score ($\hat{E}$)", fontsize=11)
    axes[1].set_xlabel("Sample Size ($n$)", fontsize=11)
    axes[1].set_ylim(0.4, 1.02)  # Focused on the upper half
    axes[1].legend(title="Dropped Features", loc="lower left")

    # Refine layout and main title
    plt.suptitle(
        f"Propensity Score Compression Profile (Case {case})\n"
        "As more features are dropped, distributions compress closer to 0.5",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    
    plt.tight_layout()

    output_dir = "probabilities"
    os.makedirs(output_dir, exist_ok=True)

    file_path = os.path.join(output_dir, f"probs_{l}_{case}.png")
    plt.savefig(file_path, bbox_inches='tight')

    plt.close()


def plot_gamma_benchmarks(df_master, output_dir="new", clip=False, save_plots=True):
    sns.set_theme(style="whitegrid")
    
    true_gamma_mapping = {
        0: 8,  1: 16, 2: 4,
        3: 8,  4: 16, 5: 4,
        6: 8,  7: 16, 8: 4,
        9: 8,  10: 16, 11: 4,
        12: 8, 13: 16, 14: 4,
        15: 8, 16: 16, 17: 4,
        18: 8, 19: 16, 20: 4
    }

    if save_plots and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    unique_cases = sorted(df_master['Case'].unique())

    for case_id in unique_cases:
        df_case = df_master[df_master['Case'] == case_id]
        
        # --- NEW V2 LOGIC: Extract max Estimated_Gamma per Sample_Size and MC_Iteration ---
        df_case_max = df_case.groupby(['Sample_Size', 'MC_Iteration'], as_index=False)['Estimated_Gamma'].max()
        fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
        
        # Render the Boxplot (Max Estimated Gammas)
        sns.boxplot(
            data=df_case_max,
            x='Sample_Size',
            y='Estimated_Gamma',
            hue='Sample_Size',
            palette='Blues_r',  
            legend=False,
            linewidth=1.5,
            fliersize=3,
            ax=ax
        )
        
        # Determine True Gamma for the subtitle instead of a target line
        true_g_text = ""
        if case_id in true_gamma_mapping:
            true_g = true_gamma_mapping[case_id]
            true_g_text = f"\n(Confounder Strength / True Gamma = {true_g})"
            
        # Format labels, titles, and dynamic Y-axis limits
        ax.set_title(
            f"Distribution of Max Estimated Gamma Across Subsets (Case {case_id}){true_g_text}",
            fontsize=14, fontweight='bold', pad=15
        )
        ax.set_xlabel("Sample Size (n)", fontsize=12, fontweight='bold', labelpad=10)
        ax.set_ylabel("Max Estimated Gamma", fontsize=12, fontweight='bold', labelpad=10)
        
        if clip:
            ax.set_ylim(0, 20)
            
        plt.tight_layout()
        
        if save_plots:
            file_path = os.path.join(output_dir, f"appendix_max_{case_id}_lmo.png")
            plt.savefig(file_path, bbox_inches='tight')
        else:
            plt.show()
            
        plt.close(fig)