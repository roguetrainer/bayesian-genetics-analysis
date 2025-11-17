"""Comparison module for PyMC and STRUCTURE results."""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Tuple, Optional, List
import matplotlib.pyplot as plt
import seaborn as sns


class ComparisonResults:
    """Container for comparison results between PyMC and STRUCTURE."""
    
    def __init__(
        self,
        pymc_results: Dict,
        structure_results: Dict,
        true_values: Optional[Dict] = None,
    ):
        """
        Initialize comparison results.
        
        Parameters
        ----------
        pymc_results : Dict
            Results from PyMC analysis
        structure_results : Dict
            Results from STRUCTURE analysis
        true_values : Dict, optional
            True parameter values if available
        """
        self.pymc_results = pymc_results
        self.structure_results = structure_results
        self.true_values = true_values
        self.metrics = {}
        
    def calculate_all_metrics(self) -> Dict:
        """Calculate all comparison metrics."""
        # Get admixture proportions
        pymc_admix = self._get_pymc_admixture()
        struct_admix = self._get_structure_admixture()
        
        # Align population labels (handle label switching)
        struct_admix_aligned = self._align_populations(pymc_admix, struct_admix)
        
        # Calculate metrics
        self.metrics["rmse"] = calculate_rmse(pymc_admix, struct_admix_aligned)
        self.metrics["correlation"] = calculate_correlation(pymc_admix, struct_admix_aligned)
        self.metrics["kl_divergence"] = calculate_kl_divergence(pymc_admix, struct_admix_aligned)
        
        # If true values available, calculate accuracy
        if self.true_values is not None:
            true_admix = self.true_values.get("true_admixture", self.true_values)
            
            # Align both to true values
            pymc_aligned = self._align_populations(true_admix, pymc_admix)
            struct_aligned = self._align_populations(true_admix, struct_admix)
            
            self.metrics["pymc_accuracy"] = {
                "rmse": calculate_rmse(true_admix, pymc_aligned),
                "correlation": calculate_correlation(true_admix, pymc_aligned),
            }
            self.metrics["structure_accuracy"] = {
                "rmse": calculate_rmse(true_admix, struct_aligned),
                "correlation": calculate_correlation(true_admix, struct_aligned),
            }
        
        # Computational efficiency
        self.metrics["computation_time"] = {
            "pymc": self.pymc_results.get("computation_time", None),
            "structure": self.structure_results.get("computation_time", None),
        }
        
        # Convergence diagnostics
        if "diagnostics" in self.pymc_results:
            self.metrics["pymc_convergence"] = {
                "max_rhat": self.pymc_results["diagnostics"]["max_rhat"],
                "min_ess": self.pymc_results["diagnostics"]["min_ess_bulk"],
            }
        
        return self.metrics
    
    def _get_pymc_admixture(self) -> np.ndarray:
        """Extract PyMC admixture proportions."""
        if "posterior_means" in self.pymc_results:
            return self.pymc_results["posterior_means"]["admixture"]
        elif "admixture_mean" in self.pymc_results:
            return self.pymc_results["admixture_mean"]
        else:
            raise ValueError("Could not find admixture in PyMC results")
    
    def _get_structure_admixture(self) -> np.ndarray:
        """Extract STRUCTURE admixture proportions."""
        if "admixture" in self.structure_results:
            return self.structure_results["admixture"]
        else:
            raise ValueError("Could not find admixture in STRUCTURE results")
    
    def _align_populations(
        self, reference: np.ndarray, target: np.ndarray
    ) -> np.ndarray:
        """
        Align population labels to handle label switching.
        
        Uses Hungarian algorithm to find best permutation.
        """
        from scipy.optimize import linear_sum_assignment
        
        n_pops = reference.shape[1]
        
        # Calculate cost matrix (negative correlation)
        cost_matrix = np.zeros((n_pops, n_pops))
        for i in range(n_pops):
            for j in range(n_pops):
                cost_matrix[i, j] = -np.corrcoef(reference[:, i], target[:, j])[0, 1]
        
        # Find optimal assignment
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Reorder target columns
        aligned = target[:, col_ind]
        
        return aligned
    
    def plot_all(self, save_dir: Optional[str] = None) -> None:
        """Create all comparison plots."""
        from .visualization import (
            plot_admixture_comparison,
            plot_accuracy_comparison,
            plot_convergence_comparison,
        )
        
        # Calculate metrics if not already done
        if not self.metrics:
            self.calculate_all_metrics()
        
        # Create figure with subplots
        fig = plt.figure(figsize=(16, 12))
        
        # Plot 1: Admixture comparison
        ax1 = plt.subplot(3, 2, 1)
        plot_admixture_comparison(
            self._get_pymc_admixture(),
            self._get_structure_admixture(),
            ax=ax1,
        )
        
        # Plot 2: Accuracy comparison (if true values available)
        if self.true_values is not None:
            ax2 = plt.subplot(3, 2, 2)
            plot_accuracy_comparison(
                self.true_values.get("true_admixture", self.true_values),
                self._get_pymc_admixture(),
                self._get_structure_admixture(),
                ax=ax2,
            )
        
        # Plot 3: Metrics summary
        ax3 = plt.subplot(3, 2, 3)
        self._plot_metrics_summary(ax3)
        
        # Plot 4: Convergence (if available)
        if "trace" in self.pymc_results:
            ax4 = plt.subplot(3, 2, 4)
            plot_convergence_comparison(self.pymc_results["trace"], ax=ax4)
        
        plt.tight_layout()
        
        if save_dir:
            plt.savefig(f"{save_dir}/comparison_summary.png", dpi=300, bbox_inches="tight")
        
        plt.show()
    
    def _plot_metrics_summary(self, ax) -> None:
        """Plot summary of comparison metrics."""
        metrics_df = pd.DataFrame([
            {"Metric": "RMSE", "Value": self.metrics["rmse"]},
            {"Metric": "Correlation", "Value": self.metrics["correlation"]},
            {"Metric": "KL Divergence", "Value": self.metrics["kl_divergence"]},
        ])
        
        if "pymc_accuracy" in self.metrics:
            metrics_df = pd.concat([metrics_df, pd.DataFrame([
                {"Metric": "PyMC RMSE vs Truth", "Value": self.metrics["pymc_accuracy"]["rmse"]},
                {"Metric": "Structure RMSE vs Truth", "Value": self.metrics["structure_accuracy"]["rmse"]},
            ])], ignore_index=True)
        
        sns.barplot(data=metrics_df, x="Metric", y="Value", ax=ax)
        ax.set_title("Comparison Metrics")
        ax.set_xlabel("")
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert comparison results to DataFrame."""
        if not self.metrics:
            self.calculate_all_metrics()
        
        # Flatten metrics dictionary
        rows = []
        for key, value in self.metrics.items():
            if isinstance(value, dict):
                for subkey, subvalue in value.items():
                    rows.append({
                        "Category": key,
                        "Metric": subkey,
                        "Value": subvalue,
                    })
            else:
                rows.append({
                    "Category": "overall",
                    "Metric": key,
                    "Value": value,
                })
        
        return pd.DataFrame(rows)


def calculate_rmse(array1: np.ndarray, array2: np.ndarray) -> float:
    """
    Calculate root mean squared error between two arrays.
    
    Parameters
    ----------
    array1 : np.ndarray
        First array
    array2 : np.ndarray
        Second array
    
    Returns
    -------
    float
        RMSE value
    """
    return np.sqrt(np.mean((array1 - array2) ** 2))


def calculate_correlation(array1: np.ndarray, array2: np.ndarray) -> float:
    """
    Calculate correlation between two arrays.
    
    Parameters
    ----------
    array1 : np.ndarray
        First array
    array2 : np.ndarray
        Second array
    
    Returns
    -------
    float
        Mean correlation across all dimensions
    """
    if array1.ndim == 2:
        # Calculate correlation for each population
        correlations = []
        for i in range(array1.shape[1]):
            corr = np.corrcoef(array1[:, i], array2[:, i])[0, 1]
            correlations.append(corr)
        return np.mean(correlations)
    else:
        return np.corrcoef(array1.flatten(), array2.flatten())[0, 1]


def calculate_kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Calculate KL divergence between two probability distributions.
    
    Parameters
    ----------
    p : np.ndarray
        First distribution (reference)
    q : np.ndarray
        Second distribution
    
    Returns
    -------
    float
        Mean KL divergence
    """
    # Add small epsilon to avoid log(0)
    epsilon = 1e-10
    p = p + epsilon
    q = q + epsilon
    
    # Normalize to ensure they sum to 1
    if p.ndim == 2:
        p = p / p.sum(axis=1, keepdims=True)
        q = q / q.sum(axis=1, keepdims=True)
        
        # Calculate KL divergence for each individual
        kl_divs = []
        for i in range(p.shape[0]):
            kl = stats.entropy(p[i], q[i])
            kl_divs.append(kl)
        return np.mean(kl_divs)
    else:
        p = p / p.sum()
        q = q / q.sum()
        return stats.entropy(p, q)


def compare_results(
    pymc_results: Dict,
    structure_results: Dict,
    true_values: Optional[Dict] = None,
    verbose: bool = True,
) -> ComparisonResults:
    """
    Main function to compare PyMC and STRUCTURE results.
    
    Parameters
    ----------
    pymc_results : Dict
        Results from PyMC analysis
    structure_results : Dict
        Results from STRUCTURE analysis
    true_values : Dict, optional
        True parameter values if available
    verbose : bool
        Print comparison summary
    
    Returns
    -------
    ComparisonResults
        Object containing all comparison metrics and plotting methods
    """
    comparison = ComparisonResults(pymc_results, structure_results, true_values)
    metrics = comparison.calculate_all_metrics()
    
    if verbose:
        print("=" * 50)
        print("COMPARISON SUMMARY")
        print("=" * 50)
        
        print(f"\nOverall Agreement:")
        print(f"  RMSE: {metrics['rmse']:.4f}")
        print(f"  Correlation: {metrics['correlation']:.4f}")
        print(f"  KL Divergence: {metrics['kl_divergence']:.4f}")
        
        if "pymc_accuracy" in metrics:
            print(f"\nAccuracy vs Ground Truth:")
            print(f"  PyMC RMSE: {metrics['pymc_accuracy']['rmse']:.4f}")
            print(f"  STRUCTURE RMSE: {metrics['structure_accuracy']['rmse']:.4f}")
        
        if "pymc_convergence" in metrics:
            print(f"\nPyMC Convergence:")
            print(f"  Max R-hat: {metrics['pymc_convergence']['max_rhat']:.3f}")
            print(f"  Min ESS: {metrics['pymc_convergence']['min_ess']:.0f}")
    
    return comparison


def compare_multiple_k(
    genotypes: np.ndarray,
    k_values: List[int] = [2, 3, 4, 5],
    n_replicates: int = 3,
) -> pd.DataFrame:
    """
    Compare PyMC and STRUCTURE across different K values.
    
    Parameters
    ----------
    genotypes : np.ndarray
        Genotype data
    k_values : List[int]
        List of K values to test
    n_replicates : int
        Number of replicates per K
    
    Returns
    -------
    pd.DataFrame
        Comparison results for all K values
    """
    from .pymc_model import run_pymc_analysis
    from .structure_runner import run_structure_analysis
    
    results = []
    
    for K in k_values:
        print(f"\nTesting K={K}")
        
        for rep in range(n_replicates):
            print(f"  Replicate {rep + 1}/{n_replicates}")
            
            # Run PyMC
            pymc_res = run_pymc_analysis(
                genotypes,
                n_populations=K,
                n_chains=2,
                n_samples=1000,
                verbose=False,
                seed=rep,
            )
            
            # Run STRUCTURE
            struct_res = run_structure_analysis(
                genotypes,
                n_populations=K,
                burnin=5000,
                mcmc_reps=10000,
                verbose=False,
                seed=rep,
            )
            
            # Compare
            comparison = compare_results(pymc_res, struct_res, verbose=False)
            metrics = comparison.metrics
            
            results.append({
                "K": K,
                "replicate": rep,
                "rmse": metrics["rmse"],
                "correlation": metrics["correlation"],
                "kl_divergence": metrics["kl_divergence"],
                "pymc_max_rhat": metrics.get("pymc_convergence", {}).get("max_rhat", np.nan),
            })
    
    return pd.DataFrame(results)


if __name__ == "__main__":
    # Example comparison with mock data
    print("Creating example comparison with mock data...")
    
    # Mock PyMC results
    n_ind, n_pop = 50, 3
    pymc_results = {
        "posterior_means": {
            "admixture": np.random.dirichlet(np.ones(n_pop), n_ind)
        },
        "diagnostics": {
            "max_rhat": 1.01,
            "min_ess_bulk": 1000,
        }
    }
    
    # Mock STRUCTURE results
    structure_results = {
        "admixture": np.random.dirichlet(np.ones(n_pop), n_ind)
    }
    
    # Mock true values
    true_values = {
        "true_admixture": np.random.dirichlet(np.ones(n_pop), n_ind)
    }
    
    # Run comparison
    comparison = compare_results(pymc_results, structure_results, true_values)
    
    # Show results as DataFrame
    print("\nComparison Results:")
    print(comparison.to_dataframe())
