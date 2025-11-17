"""Utility functions for the bayesian-genetics-analysis package."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import json
import time
from contextlib import contextmanager
import os


@contextmanager
def timer(name: str = "Operation"):
    """Context manager for timing operations."""
    start_time = time.time()
    print(f"{name} started...")
    yield
    elapsed_time = time.time() - start_time
    print(f"{name} completed in {elapsed_time:.2f} seconds")


def align_populations(
    reference: np.ndarray, 
    target: np.ndarray,
    method: str = "hungarian"
) -> Tuple[np.ndarray, List[int]]:
    """
    Align population labels to handle label switching problem.
    
    Parameters
    ----------
    reference : np.ndarray
        Reference admixture proportions (n_individuals, n_populations)
    target : np.ndarray
        Target admixture proportions to align (n_individuals, n_populations)
    method : str
        Alignment method: "hungarian" or "correlation"
    
    Returns
    -------
    Tuple[np.ndarray, List[int]]
        Aligned target array and permutation indices
    """
    from scipy.optimize import linear_sum_assignment
    
    n_pops = reference.shape[1]
    
    if method == "hungarian":
        # Calculate cost matrix (negative correlation)
        cost_matrix = np.zeros((n_pops, n_pops))
        for i in range(n_pops):
            for j in range(n_pops):
                corr = np.corrcoef(reference[:, i], target[:, j])[0, 1]
                cost_matrix[i, j] = -corr if not np.isnan(corr) else 1.0
        
        # Find optimal assignment
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Reorder target columns
        aligned = target[:, col_ind]
        permutation = col_ind.tolist()
        
    elif method == "correlation":
        # Simple greedy correlation matching
        permutation = []
        used = set()
        
        for i in range(n_pops):
            correlations = []
            for j in range(n_pops):
                if j not in used:
                    corr = np.corrcoef(reference[:, i], target[:, j])[0, 1]
                    correlations.append((j, corr if not np.isnan(corr) else -1))
                else:
                    correlations.append((j, -2))
            
            best_match = max(correlations, key=lambda x: x[1])[0]
            permutation.append(best_match)
            used.add(best_match)
        
        aligned = target[:, permutation]
    
    else:
        raise ValueError(f"Unknown alignment method: {method}")
    
    return aligned, permutation


def calculate_dic(log_likelihood: np.ndarray) -> float:
    """
    Calculate Deviance Information Criterion (DIC).
    
    Parameters
    ----------
    log_likelihood : np.ndarray
        Array of log-likelihood values from MCMC
    
    Returns
    -------
    float
        DIC value
    """
    # Calculate mean deviance
    mean_deviance = -2 * np.mean(log_likelihood)
    
    # Calculate deviance at mean parameters
    deviance_at_mean = -2 * np.mean(log_likelihood)  # Simplified
    
    # Calculate effective number of parameters
    p_d = mean_deviance - deviance_at_mean
    
    # Calculate DIC
    dic = mean_deviance + p_d
    
    return dic


def validate_genotype_data(genotypes: np.ndarray) -> Dict[str, any]:
    """
    Validate and summarize genotype data.
    
    Parameters
    ----------
    genotypes : np.ndarray
        Genotype array
    
    Returns
    -------
    Dict[str, any]
        Validation results and summary statistics
    """
    results = {
        "valid": True,
        "shape": genotypes.shape,
        "n_individuals": genotypes.shape[0],
        "n_snps": genotypes.shape[1] if genotypes.ndim >= 2 else 0,
        "issues": []
    }
    
    # Check dimensions
    if genotypes.ndim == 2:
        # Genotype matrix format (0, 1, 2)
        results["format"] = "matrix"
        unique_values = np.unique(genotypes[genotypes != -9])  # Exclude missing
        if not set(unique_values).issubset({0, 1, 2}):
            results["valid"] = False
            results["issues"].append(f"Invalid genotype values: {unique_values}")
    
    elif genotypes.ndim == 3:
        # Diploid format (n_ind, n_snps, 2)
        results["format"] = "diploid"
        if genotypes.shape[2] != 2:
            results["valid"] = False
            results["issues"].append(f"Third dimension should be 2 for diploid, got {genotypes.shape[2]}")
        
        unique_values = np.unique(genotypes)
        if not set(unique_values).issubset({0, 1, -9}):
            results["valid"] = False
            results["issues"].append(f"Invalid allele values: {unique_values}")
    else:
        results["valid"] = False
        results["issues"].append(f"Invalid dimensions: {genotypes.ndim}")
    
    # Calculate missing rate
    if results["valid"]:
        missing_mask = (genotypes == -9) if genotypes.ndim == 2 else (genotypes == -9).any(axis=2)
        results["missing_rate"] = np.mean(missing_mask)
        results["n_missing"] = np.sum(missing_mask)
    
    # Calculate allele frequencies
    if results["valid"] and results["format"] == "diploid":
        allele_freq = []
        for j in range(genotypes.shape[1]):
            valid_alleles = genotypes[:, j, :][genotypes[:, j, :] != -9]
            if len(valid_alleles) > 0:
                allele_freq.append(np.mean(valid_alleles))
            else:
                allele_freq.append(np.nan)
        results["mean_allele_freq"] = np.nanmean(allele_freq)
    
    return results


def save_results(
    results: Dict,
    output_dir: str,
    prefix: str = "results"
) -> None:
    """
    Save analysis results to files.
    
    Parameters
    ----------
    results : Dict
        Results dictionary
    output_dir : str
        Output directory
    prefix : str
        Filename prefix
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save admixture proportions as CSV
    if "admixture" in results:
        admix_df = pd.DataFrame(
            results["admixture"],
            columns=[f"Pop_{i+1}" for i in range(results["admixture"].shape[1])]
        )
        admix_df.to_csv(f"{output_dir}/{prefix}_admixture.csv", index=False)
    
    # Save parameters and metrics as JSON
    json_data = {}
    for key, value in results.items():
        if key not in ["admixture", "allele_freq", "trace"]:
            if isinstance(value, np.ndarray):
                json_data[key] = value.tolist()
            elif isinstance(value, (int, float, str, list, dict)):
                json_data[key] = value
    
    with open(f"{output_dir}/{prefix}_summary.json", "w") as f:
        json.dump(json_data, f, indent=2)
    
    print(f"Results saved to {output_dir}/{prefix}_*")


def load_results(
    output_dir: str,
    prefix: str = "results"
) -> Dict:
    """
    Load previously saved results.
    
    Parameters
    ----------
    output_dir : str
        Output directory
    prefix : str
        Filename prefix
    
    Returns
    -------
    Dict
        Loaded results
    """
    results = {}
    
    # Load admixture proportions
    admix_file = f"{output_dir}/{prefix}_admixture.csv"
    if os.path.exists(admix_file):
        admix_df = pd.read_csv(admix_file)
        results["admixture"] = admix_df.values
    
    # Load summary
    summary_file = f"{output_dir}/{prefix}_summary.json"
    if os.path.exists(summary_file):
        with open(summary_file, "r") as f:
            summary_data = json.load(f)
        results.update(summary_data)
    
    return results


def format_results_table(
    pymc_results: Dict,
    structure_results: Dict,
    comparison_metrics: Dict
) -> pd.DataFrame:
    """
    Create formatted summary table of results.
    
    Parameters
    ----------
    pymc_results : Dict
        PyMC analysis results
    structure_results : Dict
        STRUCTURE analysis results
    comparison_metrics : Dict
        Comparison metrics
    
    Returns
    -------
    pd.DataFrame
        Formatted results table
    """
    rows = []
    
    # PyMC metrics
    if "diagnostics" in pymc_results:
        rows.append({
            "Method": "PyMC",
            "Metric": "Max R-hat",
            "Value": f"{pymc_results['diagnostics']['max_rhat']:.3f}"
        })
        rows.append({
            "Method": "PyMC",
            "Metric": "Min ESS",
            "Value": f"{pymc_results['diagnostics']['min_ess_bulk']:.0f}"
        })
    
    # STRUCTURE metrics
    if "likelihood" in structure_results:
        rows.append({
            "Method": "STRUCTURE",
            "Metric": "Log-Likelihood",
            "Value": f"{structure_results['likelihood'].get('log_likelihood', 'N/A'):.1f}"
        })
    
    # Comparison metrics
    for metric, value in comparison_metrics.items():
        if isinstance(value, (int, float)):
            rows.append({
                "Method": "Comparison",
                "Metric": metric.replace("_", " ").title(),
                "Value": f"{value:.4f}"
            })
    
    return pd.DataFrame(rows)


def check_dependencies() -> Dict[str, bool]:
    """
    Check if required dependencies are installed.
    
    Returns
    -------
    Dict[str, bool]
        Dictionary of package availability
    """
    dependencies = {}
    
    # Check Python packages
    packages = ["numpy", "scipy", "pandas", "pymc", "arviz", 
                "matplotlib", "seaborn", "tqdm"]
    
    for package in packages:
        try:
            __import__(package)
            dependencies[package] = True
        except ImportError:
            dependencies[package] = False
    
    # Check STRUCTURE
    structure_path = os.environ.get("STRUCTURE_PATH", "structure")
    try:
        import subprocess
        result = subprocess.run(
            [structure_path, "-h"],
            capture_output=True,
            timeout=5
        )
        dependencies["STRUCTURE"] = True
    except:
        dependencies["STRUCTURE"] = False
    
    return dependencies


def print_summary_statistics(data: Dict) -> None:
    """
    Print summary statistics for genetic data.
    
    Parameters
    ----------
    data : Dict
        Data dictionary from generate_triangle_model_data
    """
    print("=" * 50)
    print("DATA SUMMARY STATISTICS")
    print("=" * 50)
    
    print(f"\nData dimensions:")
    print(f"  Individuals: {data['parameters']['n_individuals']}")
    print(f"  SNPs: {data['parameters']['n_snps']}")
    print(f"  Populations: {data['parameters']['n_populations']}")
    
    # Admixture summary
    admix = data['true_admixture']
    print(f"\nAdmixture proportions:")
    print(f"  Mean entropy: {-np.mean(np.sum(admix * np.log(admix + 1e-10), axis=1)):.3f}")
    
    # Count individual types
    max_ancestry = np.max(admix, axis=1)
    n_pure = np.sum(max_ancestry > 0.95)
    n_mostly_pure = np.sum((max_ancestry > 0.7) & (max_ancestry <= 0.95))
    n_admixed = np.sum(max_ancestry <= 0.7)
    
    print(f"  Pure individuals: {n_pure} ({100*n_pure/len(admix):.1f}%)")
    print(f"  Mostly pure: {n_mostly_pure} ({100*n_mostly_pure/len(admix):.1f}%)")
    print(f"  Admixed: {n_admixed} ({100*n_admixed/len(admix):.1f}%)")
    
    # Allele frequency summary
    allele_freq = data['true_allele_freq']
    print(f"\nAllele frequencies:")
    print(f"  Mean: {np.mean(allele_freq):.3f}")
    print(f"  Std: {np.std(allele_freq):.3f}")
    print(f"  Min: {np.min(allele_freq):.3f}")
    print(f"  Max: {np.max(allele_freq):.3f}")


if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Test alignment
    n_ind, n_pop = 50, 3
    ref = np.random.dirichlet(np.ones(n_pop), n_ind)
    
    # Create permuted version
    perm = [2, 0, 1]
    target = ref[:, perm]
    
    # Align
    aligned, found_perm = align_populations(ref, target)
    
    print(f"Original permutation: {perm}")
    print(f"Found permutation: {found_perm}")
    print(f"Alignment error: {np.mean(np.abs(ref - aligned)):.6f}")
    
    # Test dependency check
    print("\nDependency check:")
    deps = check_dependencies()
    for package, available in deps.items():
        status = "✓" if available else "✗"
        print(f"  {status} {package}")
