"""Visualization module for genetic admixture analysis."""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pandas as pd
from typing import Optional, List, Tuple, Dict
import arviz as az
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection


def plot_admixture_barplot(
    admixture_proportions: np.ndarray,
    individual_labels: Optional[List[str]] = None,
    population_labels: Optional[List[str]] = None,
    title: str = "Individual Ancestry Proportions",
    figsize: Tuple[float, float] = (15, 6),
    colors: Optional[List[str]] = None,
    sort_by: Optional[str] = None,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Create standard admixture barplot (like STRUCTURE/ADMIXTURE output).
    
    Parameters
    ----------
    admixture_proportions : np.ndarray
        Shape (n_individuals, n_populations) admixture proportions
    individual_labels : List[str], optional
        Labels for individuals
    population_labels : List[str], optional
        Labels for populations
    title : str
        Plot title
    figsize : Tuple[float, float]
        Figure size
    colors : List[str], optional
        Colors for each population
    sort_by : str, optional
        How to sort individuals ('pop1', 'pop2', etc., or 'entropy')
    ax : plt.Axes, optional
        Existing axes to plot on
    
    Returns
    -------
    plt.Figure
        The figure object
    """
    n_individuals, n_populations = admixture_proportions.shape
    
    # Set up colors
    if colors is None:
        colors = sns.color_palette("Set1", n_populations)
    
    # Set up labels
    if individual_labels is None:
        individual_labels = [f"Ind_{i}" for i in range(n_individuals)]
    
    if population_labels is None:
        population_labels = [f"Pop_{i+1}" for i in range(n_populations)]
    
    # Sort individuals if requested
    if sort_by is not None:
        if sort_by == "entropy":
            # Sort by entropy (mixing)
            entropy = -np.sum(admixture_proportions * 
                            np.log(admixture_proportions + 1e-10), axis=1)
            sort_idx = np.argsort(entropy)
        elif sort_by.startswith("pop"):
            # Sort by specific population ancestry
            pop_idx = int(sort_by.replace("pop", "")) - 1
            sort_idx = np.argsort(-admixture_proportions[:, pop_idx])
        else:
            sort_idx = np.arange(n_individuals)
    else:
        sort_idx = np.arange(n_individuals)
    
    # Reorder data
    admixture_proportions = admixture_proportions[sort_idx]
    individual_labels = [individual_labels[i] for i in sort_idx]
    
    # Create plot
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    
    # Create stacked bars
    bottom = np.zeros(n_individuals)
    for pop in range(n_populations):
        ax.bar(range(n_individuals), 
               admixture_proportions[:, pop],
               bottom=bottom,
               color=colors[pop],
               label=population_labels[pop],
               width=1.0)
        bottom += admixture_proportions[:, pop]
    
    # Formatting
    ax.set_xlim(-0.5, n_individuals - 0.5)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Individual")
    ax.set_ylabel("Ancestry Proportion")
    ax.set_title(title)
    
    # Set x-ticks
    if n_individuals <= 50:
        ax.set_xticks(range(0, n_individuals, max(1, n_individuals // 20)))
        ax.set_xticklabels([individual_labels[i] for i in 
                           range(0, n_individuals, max(1, n_individuals // 20))],
                          rotation=45, ha="right")
    else:
        ax.set_xticks([])
    
    # Legend
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    
    plt.tight_layout()
    
    return fig


def plot_convergence_diagnostics(
    trace: az.InferenceData,
    var_names: Optional[List[str]] = None,
    figsize: Tuple[float, float] = (15, 10),
) -> plt.Figure:
    """
    Plot convergence diagnostics for MCMC chains.
    
    Parameters
    ----------
    trace : az.InferenceData
        ArviZ InferenceData object from PyMC
    var_names : List[str], optional
        Variables to plot
    figsize : Tuple[float, float]
        Figure size
    
    Returns
    -------
    plt.Figure
        The figure object
    """
    if var_names is None:
        var_names = ["admixture", "allele_freq"]
    
    # Filter to available variables
    available_vars = []
    for var in var_names:
        if var in trace.posterior:
            available_vars.append(var)
    
    if not available_vars:
        print("No variables found in trace")
        return None
    
    # Create diagnostic plots
    fig, axes = plt.subplots(len(available_vars), 3, figsize=figsize)
    
    if len(available_vars) == 1:
        axes = axes.reshape(1, -1)
    
    for i, var in enumerate(available_vars):
        # Trace plot
        data = trace.posterior[var]
        
        # Sample a few dimensions if high-dimensional
        if len(data.shape) > 3:  # More than chain, draw, single dimension
            # Take first few individuals/populations
            n_show = min(5, data.shape[-2])
            for j in range(n_show):
                if len(data.shape) == 4:  # e.g., admixture with (chain, draw, ind, pop)
                    axes[i, 0].plot(data[:, :, j, 0].values.flatten(), 
                                  alpha=0.5, label=f"Dim {j}")
                else:
                    axes[i, 0].plot(data[:, :, j].values.flatten(), 
                                  alpha=0.5, label=f"Dim {j}")
        else:
            axes[i, 0].plot(data.values.flatten(), alpha=0.7)
        
        axes[i, 0].set_title(f"{var} - Trace")
        axes[i, 0].set_xlabel("Iteration")
        axes[i, 0].set_ylabel("Value")
        
        # Autocorrelation
        az.plot_autocorr(trace, var_names=[var], ax=axes[i, 1], 
                         combined=True, show=False)
        axes[i, 1].set_title(f"{var} - Autocorrelation")
        
        # Posterior distribution
        az.plot_posterior(trace, var_names=[var], ax=axes[i, 2], 
                         show=False, kind="hist")
        axes[i, 2].set_title(f"{var} - Posterior")
    
    plt.suptitle("Convergence Diagnostics", fontsize=14, y=1.02)
    plt.tight_layout()
    
    return fig


def plot_comparison_scatter(
    values1: np.ndarray,
    values2: np.ndarray,
    labels: Tuple[str, str] = ("PyMC", "STRUCTURE"),
    title: str = "Method Comparison",
    figsize: Tuple[float, float] = (8, 8),
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Create scatter plot comparing two methods.
    
    Parameters
    ----------
    values1 : np.ndarray
        First set of values
    values2 : np.ndarray
        Second set of values
    labels : Tuple[str, str]
        Labels for x and y axes
    title : str
        Plot title
    figsize : Tuple[float, float]
        Figure size
    ax : plt.Axes, optional
        Existing axes
    
    Returns
    -------
    plt.Figure
        The figure object
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()
    
    # Flatten arrays if needed
    values1_flat = values1.flatten()
    values2_flat = values2.flatten()
    
    # Create scatter plot
    ax.scatter(values1_flat, values2_flat, alpha=0.5, s=20)
    
    # Add identity line
    min_val = min(values1_flat.min(), values2_flat.min())
    max_val = max(values1_flat.max(), values2_flat.max())
    ax.plot([min_val, max_val], [min_val, max_val], 
           'r--', alpha=0.5, label="Identity")
    
    # Calculate correlation
    correlation = np.corrcoef(values1_flat, values2_flat)[0, 1]
    
    # Formatting
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_title(f"{title}\n(Correlation: {correlation:.3f})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    
    return fig


def create_triangle_plot(
    admixture_proportions: np.ndarray,
    title: str = "Three-Population Admixture",
    figsize: Tuple[float, float] = (10, 8),
    point_size: int = 50,
    colors: Optional[np.ndarray] = None,
) -> plt.Figure:
    """
    Create ternary/triangle plot for three-population admixture.
    
    Parameters
    ----------
    admixture_proportions : np.ndarray
        Shape (n_individuals, 3) admixture proportions
    title : str
        Plot title
    figsize : Tuple[float, float]
        Figure size
    point_size : int
        Size of scatter points
    colors : np.ndarray, optional
        Colors for each point
    
    Returns
    -------
    plt.Figure
        The figure object
    """
    if admixture_proportions.shape[1] != 3:
        raise ValueError("Triangle plot requires exactly 3 populations")
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Convert to Cartesian coordinates for equilateral triangle
    # Pop1 at (0, 0), Pop2 at (1, 0), Pop3 at (0.5, sqrt(3)/2)
    x = admixture_proportions[:, 1] + 0.5 * admixture_proportions[:, 2]
    y = admixture_proportions[:, 2] * np.sqrt(3) / 2
    
    # Create scatter plot
    if colors is None:
        # Color by maximum ancestry
        max_ancestry = np.argmax(admixture_proportions, axis=1)
        colors = max_ancestry
    
    scatter = ax.scatter(x, y, c=colors, s=point_size, alpha=0.6, 
                        cmap="viridis", edgecolors='black', linewidth=0.5)
    
    # Draw triangle
    triangle = Polygon([(0, 0), (1, 0), (0.5, np.sqrt(3)/2)], 
                      fill=False, edgecolor='black', linewidth=2)
    ax.add_patch(triangle)
    
    # Add grid lines
    for i in range(1, 10):
        alpha = i / 10
        # Lines parallel to each side
        # Pop1 lines
        ax.plot([alpha, 0.5 + alpha/2], 
               [0, alpha * np.sqrt(3)/2], 
               'gray', alpha=0.2, linewidth=0.5)
        # Pop2 lines
        ax.plot([1-alpha, 0.5 - alpha/2], 
               [0, alpha * np.sqrt(3)/2], 
               'gray', alpha=0.2, linewidth=0.5)
        # Pop3 lines
        ax.plot([alpha/2, 1 - alpha/2], 
               [alpha * np.sqrt(3)/2, alpha * np.sqrt(3)/2], 
               'gray', alpha=0.2, linewidth=0.5)
    
    # Add labels
    ax.text(-0.05, -0.05, "Pop 1", fontsize=12, fontweight='bold')
    ax.text(1.05, -0.05, "Pop 2", fontsize=12, fontweight='bold')
    ax.text(0.5, np.sqrt(3)/2 + 0.05, "Pop 3", fontsize=12, 
           fontweight='bold', ha='center')
    
    # Formatting
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, np.sqrt(3)/2 + 0.1)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
    
    # Add colorbar if using continuous colors
    if isinstance(colors, np.ndarray) and colors.ndim == 1:
        plt.colorbar(scatter, ax=ax, label="Value", shrink=0.8)
    
    return fig


def plot_admixture_comparison(
    pymc_admixture: np.ndarray,
    structure_admixture: np.ndarray,
    ax: Optional[plt.Axes] = None,
) -> None:
    """Plot side-by-side admixture barplots for comparison."""
    if ax is None:
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    else:
        axes = [ax, ax.twinx()]
    
    # Plot PyMC results
    plot_admixture_barplot(pymc_admixture, title="PyMC", ax=axes[0])
    
    # Plot STRUCTURE results
    plot_admixture_barplot(structure_admixture, title="STRUCTURE", ax=axes[1])
    
    plt.suptitle("Admixture Proportion Comparison", fontsize=14)


def plot_accuracy_comparison(
    true_admixture: np.ndarray,
    pymc_admixture: np.ndarray,
    structure_admixture: np.ndarray,
    ax: Optional[plt.Axes] = None,
) -> None:
    """Plot accuracy comparison against ground truth."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    # Calculate RMSE for each individual
    n_individuals = true_admixture.shape[0]
    pymc_rmse = np.sqrt(np.mean((true_admixture - pymc_admixture) ** 2, axis=1))
    struct_rmse = np.sqrt(np.mean((true_admixture - structure_admixture) ** 2, axis=1))
    
    # Create DataFrame for plotting
    df = pd.DataFrame({
        'Individual': np.repeat(range(n_individuals), 2),
        'Method': ['PyMC', 'STRUCTURE'] * n_individuals,
        'RMSE': np.concatenate([pymc_rmse, struct_rmse])
    })
    
    # Create violin plot
    sns.violinplot(data=df, x='Method', y='RMSE', ax=ax)
    ax.set_title('Accuracy vs Ground Truth')
    ax.set_ylabel('RMSE per Individual')


def plot_convergence_comparison(
    trace: az.InferenceData,
    ax: Optional[plt.Axes] = None,
) -> None:
    """Plot convergence comparison for PyMC."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    # Extract R-hat values
    summary = az.summary(trace, var_names=["admixture"])
    rhats = summary["r_hat"].values
    
    # Create histogram
    ax.hist(rhats, bins=30, alpha=0.7, color='blue', edgecolor='black')
    ax.axvline(1.01, color='red', linestyle='--', label='R-hat = 1.01')
    ax.set_xlabel('R-hat')
    ax.set_ylabel('Count')
    ax.set_title('Convergence Diagnostic (R-hat Distribution)')
    ax.legend()


def plot_allele_frequency_comparison(
    pymc_allele_freq: np.ndarray,
    structure_allele_freq: Optional[np.ndarray] = None,
    true_allele_freq: Optional[np.ndarray] = None,
    n_snps_to_show: int = 20,
    figsize: Tuple[float, float] = (12, 8),
) -> plt.Figure:
    """
    Compare allele frequencies across methods.
    
    Parameters
    ----------
    pymc_allele_freq : np.ndarray
        PyMC allele frequencies (n_populations, n_snps)
    structure_allele_freq : np.ndarray, optional
        STRUCTURE allele frequencies
    true_allele_freq : np.ndarray, optional
        True allele frequencies
    n_snps_to_show : int
        Number of SNPs to display
    figsize : Tuple[float, float]
        Figure size
    
    Returns
    -------
    plt.Figure
        The figure object
    """
    n_populations, n_snps = pymc_allele_freq.shape
    n_snps_to_show = min(n_snps_to_show, n_snps)
    
    # Select random SNPs to show
    snp_indices = np.random.choice(n_snps, n_snps_to_show, replace=False)
    snp_indices = np.sort(snp_indices)
    
    fig, axes = plt.subplots(n_populations, 1, figsize=figsize, sharex=True)
    
    if n_populations == 1:
        axes = [axes]
    
    for pop in range(n_populations):
        ax = axes[pop]
        
        # Plot PyMC frequencies
        ax.plot(snp_indices, pymc_allele_freq[pop, snp_indices], 
               'bo-', label='PyMC', alpha=0.7)
        
        # Plot STRUCTURE frequencies if available
        if structure_allele_freq is not None:
            ax.plot(snp_indices, structure_allele_freq[pop, snp_indices], 
                   'rs-', label='STRUCTURE', alpha=0.7)
        
        # Plot true frequencies if available
        if true_allele_freq is not None:
            ax.plot(snp_indices, true_allele_freq[pop, snp_indices], 
                   'g--', label='True', alpha=0.7)
        
        ax.set_ylabel(f'Pop {pop+1}\nAllele Freq')
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
    
    axes[-1].set_xlabel('SNP Index')
    plt.suptitle('Allele Frequency Comparison', fontsize=14)
    plt.tight_layout()
    
    return fig


def plot_model_selection(
    results_df: pd.DataFrame,
    metric: str = 'waic',
    figsize: Tuple[float, float] = (10, 6),
) -> plt.Figure:
    """
    Plot model selection results for different K values.
    
    Parameters
    ----------
    results_df : pd.DataFrame
        DataFrame with columns 'K', metric, etc.
    metric : str
        Metric to plot ('waic', 'loo', 'likelihood')
    figsize : Tuple[float, float]
        Figure size
    
    Returns
    -------
    plt.Figure
        The figure object
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Group by K and calculate mean and std
    grouped = results_df.groupby('K')[metric].agg(['mean', 'std'])
    
    # Plot with error bars
    ax.errorbar(grouped.index, grouped['mean'], yerr=grouped['std'],
               fmt='o-', capsize=5, capthick=2, markersize=8)
    
    # Highlight best K
    best_k = grouped['mean'].idxmin() if metric in ['waic', 'loo'] else grouped['mean'].idxmax()
    ax.scatter(best_k, grouped.loc[best_k, 'mean'], 
              color='red', s=200, marker='*', zorder=10,
              label=f'Best K={best_k}')
    
    ax.set_xlabel('Number of Populations (K)', fontsize=12)
    ax.set_ylabel(metric.upper(), fontsize=12)
    ax.set_title(f'Model Selection: {metric.upper()} vs K', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Set integer x-ticks
    ax.set_xticks(grouped.index)
    
    return fig


if __name__ == "__main__":
    # Test visualization functions with mock data
    print("Testing visualization functions...")
    
    # Generate mock data
    n_individuals = 50
    n_populations = 3
    
    mock_admixture = np.random.dirichlet(
        np.ones(n_populations), n_individuals
    )
    
    # Test admixture barplot
    fig = plot_admixture_barplot(
        mock_admixture,
        title="Test Admixture Barplot"
    )
    plt.show()
    
    # Test triangle plot
    if n_populations == 3:
        fig = create_triangle_plot(
            mock_admixture,
            title="Test Triangle Plot"
        )
        plt.show()
    
    print("Visualization tests complete!")
