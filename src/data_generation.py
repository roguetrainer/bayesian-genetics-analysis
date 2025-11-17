"""Data generation module for simulated genetic admixture data."""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, List
import json
import h5py


def generate_triangle_model_data(
    n_individuals: int = 200,
    n_snps: int = 100,
    n_populations: int = 3,
    admixture_alpha: float = 1.0,
    allele_freq_alpha: float = 2.0,
    allele_freq_beta: float = 2.0,
    seed: Optional[int] = None,
) -> Dict:
    """
    Generate simulated genetic data from a three-population triangle model.
    
    Parameters
    ----------
    n_individuals : int
        Number of individuals to simulate
    n_snps : int
        Number of SNPs (genetic markers) to simulate
    n_populations : int
        Number of ancestral populations (default 3 for triangle model)
    admixture_alpha : float
        Dirichlet alpha parameter for admixture proportions
    allele_freq_alpha : float
        Beta alpha parameter for allele frequencies
    allele_freq_beta : float
        Beta beta parameter for allele frequencies
    seed : int, optional
        Random seed for reproducibility
    
    Returns
    -------
    Dict
        Dictionary containing:
        - genotypes: (n_individuals, n_snps, 2) array of genotype data
        - true_admixture: (n_individuals, n_populations) true admixture proportions
        - true_allele_freq: (n_populations, n_snps) true allele frequencies
        - individual_info: DataFrame with individual metadata
        - snp_info: DataFrame with SNP metadata
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate true admixture proportions for different individual types
    true_admixture = _generate_admixture_proportions(
        n_individuals, n_populations, admixture_alpha
    )
    
    # Generate true allele frequencies for each population
    true_allele_freq = np.random.beta(
        allele_freq_alpha, allele_freq_beta, (n_populations, n_snps)
    )
    
    # Generate genotypes based on admixture and allele frequencies
    genotypes = _generate_genotypes(
        n_individuals, n_snps, n_populations, true_admixture, true_allele_freq
    )
    
    # Create metadata DataFrames
    individual_info = _create_individual_metadata(n_individuals, true_admixture)
    snp_info = _create_snp_metadata(n_snps)
    
    return {
        "genotypes": genotypes,
        "true_admixture": true_admixture,
        "true_allele_freq": true_allele_freq,
        "individual_info": individual_info,
        "snp_info": snp_info,
        "parameters": {
            "n_individuals": n_individuals,
            "n_snps": n_snps,
            "n_populations": n_populations,
            "admixture_alpha": admixture_alpha,
            "allele_freq_alpha": allele_freq_alpha,
            "allele_freq_beta": allele_freq_beta,
            "seed": seed,
        },
    }


def _generate_admixture_proportions(
    n_individuals: int, n_populations: int, alpha: float
) -> np.ndarray:
    """
    Generate realistic admixture proportions with pure and admixed individuals.
    
    40% pure from each population, 20% admixed.
    """
    admixture = np.zeros((n_individuals, n_populations))
    
    # Calculate number of each type
    n_pure_per_pop = int(0.4 * n_individuals / n_populations)
    n_admixed = n_individuals - (n_pure_per_pop * n_populations)
    
    idx = 0
    # Pure individuals from each population
    for pop in range(n_populations):
        for _ in range(n_pure_per_pop):
            admixture[idx] = np.zeros(n_populations)
            admixture[idx, pop] = 1.0
            idx += 1
    
    # Admixed individuals
    for _ in range(n_admixed):
        # Generate from Dirichlet with some structure
        if np.random.random() < 0.5:
            # Two-way admixture
            pops = np.random.choice(n_populations, 2, replace=False)
            admixture[idx, pops] = np.random.dirichlet([alpha, alpha])
        else:
            # Three-way admixture
            admixture[idx] = np.random.dirichlet([alpha] * n_populations)
        idx += 1
    
    # Shuffle to mix individual types
    np.random.shuffle(admixture)
    
    return admixture


def _generate_genotypes(
    n_individuals: int,
    n_snps: int,
    n_populations: int,
    admixture: np.ndarray,
    allele_freq: np.ndarray,
) -> np.ndarray:
    """Generate genotypes based on admixture model."""
    genotypes = np.zeros((n_individuals, n_snps, 2), dtype=int)
    
    for i in range(n_individuals):
        for j in range(n_snps):
            for allele in range(2):
                # Sample population of origin for this allele
                pop = np.random.choice(n_populations, p=admixture[i])
                # Sample allele based on population allele frequency
                genotypes[i, j, allele] = np.random.binomial(1, allele_freq[pop, j])
    
    return genotypes


def _create_individual_metadata(
    n_individuals: int, admixture: np.ndarray
) -> pd.DataFrame:
    """Create DataFrame with individual metadata."""
    # Determine individual type based on admixture
    individual_types = []
    for i in range(n_individuals):
        max_ancestry = np.max(admixture[i])
        if max_ancestry > 0.95:
            individual_types.append("pure")
        elif max_ancestry > 0.7:
            individual_types.append("mostly_pure")
        else:
            individual_types.append("admixed")
    
    return pd.DataFrame({
        "individual_id": [f"IND_{i:03d}" for i in range(n_individuals)],
        "type": individual_types,
        "max_ancestry": np.max(admixture, axis=1),
        "entropy": -np.sum(admixture * np.log(admixture + 1e-10), axis=1),
    })


def _create_snp_metadata(n_snps: int) -> pd.DataFrame:
    """Create DataFrame with SNP metadata."""
    return pd.DataFrame({
        "snp_id": [f"SNP_{i:04d}" for i in range(n_snps)],
        "chromosome": np.random.choice(22, n_snps) + 1,
        "position": np.sort(np.random.randint(1, 1000000, n_snps)),
    })


def generate_genotype_matrix(
    genotypes: np.ndarray, missing_rate: float = 0.0
) -> np.ndarray:
    """
    Convert diploid genotypes to genotype matrix format (0, 1, 2).
    
    Parameters
    ----------
    genotypes : np.ndarray
        Shape (n_individuals, n_snps, 2) diploid genotypes
    missing_rate : float
        Proportion of genotypes to set as missing (-9)
    
    Returns
    -------
    np.ndarray
        Shape (n_individuals, n_snps) with values 0, 1, 2, or -9 (missing)
    """
    # Sum the two alleles to get 0, 1, or 2
    genotype_matrix = genotypes.sum(axis=2)
    
    # Add missing data if specified
    if missing_rate > 0:
        n_missing = int(missing_rate * genotypes.shape[0] * genotypes.shape[1])
        missing_idx = np.random.choice(
            genotypes.shape[0] * genotypes.shape[1], n_missing, replace=False
        )
        flat_matrix = genotype_matrix.flatten()
        flat_matrix[missing_idx] = -9
        genotype_matrix = flat_matrix.reshape(genotypes.shape[:2])
    
    return genotype_matrix


def save_genotype_data(data: Dict, output_dir: str = "data/simulated") -> None:
    """
    Save generated data to files for use with STRUCTURE and PyMC.
    
    Parameters
    ----------
    data : Dict
        Output from generate_triangle_model_data
    output_dir : str
        Directory to save files
    """
    import os
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save genotype matrix for STRUCTURE
    genotype_matrix = generate_genotype_matrix(data["genotypes"])
    _save_structure_format(
        genotype_matrix,
        data["individual_info"],
        f"{output_dir}/genotypes_structure.txt"
    )
    
    # Save HDF5 format for PyMC
    with h5py.File(f"{output_dir}/genotypes_pymc.h5", "w") as f:
        f.create_dataset("genotypes", data=data["genotypes"])
        f.create_dataset("true_admixture", data=data["true_admixture"])
        f.create_dataset("true_allele_freq", data=data["true_allele_freq"])
        f.attrs["parameters"] = json.dumps(data["parameters"])
    
    # Save metadata as CSV
    data["individual_info"].to_csv(f"{output_dir}/individuals.csv", index=False)
    data["snp_info"].to_csv(f"{output_dir}/snps.csv", index=False)
    
    print(f"Data saved to {output_dir}/")


def _save_structure_format(
    genotype_matrix: np.ndarray,
    individual_info: pd.DataFrame,
    filename: str
) -> None:
    """Save genotypes in STRUCTURE format."""
    with open(filename, "w") as f:
        for i in range(genotype_matrix.shape[0]):
            # Individual ID and population (use 1 for unknown)
            f.write(f"{individual_info.iloc[i]['individual_id']}\t1\t")
            
            # Convert genotypes to STRUCTURE format (two rows per individual)
            for j in range(genotype_matrix.shape[1]):
                if genotype_matrix[i, j] == -9:  # Missing data
                    f.write("-9\t-9\t")
                elif genotype_matrix[i, j] == 0:
                    f.write("1\t1\t")
                elif genotype_matrix[i, j] == 1:
                    f.write("1\t2\t")
                elif genotype_matrix[i, j] == 2:
                    f.write("2\t2\t")
            f.write("\n")


def load_genotype_data(data_dir: str = "data/simulated") -> Dict:
    """
    Load previously saved genotype data.
    
    Parameters
    ----------
    data_dir : str
        Directory containing saved data files
    
    Returns
    -------
    Dict
        Loaded data dictionary
    """
    with h5py.File(f"{data_dir}/genotypes_pymc.h5", "r") as f:
        data = {
            "genotypes": f["genotypes"][:],
            "true_admixture": f["true_admixture"][:],
            "true_allele_freq": f["true_allele_freq"][:],
            "parameters": json.loads(f.attrs["parameters"]),
        }
    
    data["individual_info"] = pd.read_csv(f"{data_dir}/individuals.csv")
    data["snp_info"] = pd.read_csv(f"{data_dir}/snps.csv")
    
    return data


if __name__ == "__main__":
    # Generate example data
    data = generate_triangle_model_data(seed=42)
    save_genotype_data(data)
    print(f"Generated data for {data['parameters']['n_individuals']} individuals")
    print(f"and {data['parameters']['n_snps']} SNPs")
    print(f"True admixture shape: {data['true_admixture'].shape}")
