"""PyMC implementation of the Bayesian admixture model."""

import numpy as np
import pymc as pm
import arviz as az
from typing import Dict, Optional, Tuple, List
import warnings
from tqdm import tqdm


class AdmixtureModel:
    """PyMC implementation of the Bayesian admixture model."""
    
    def __init__(
        self,
        genotypes: np.ndarray,
        n_populations: int,
        alpha_prior: float = 1.0,
        allele_freq_prior: Tuple[float, float] = (1.0, 1.0),
    ):
        """
        Initialize the admixture model.
        
        Parameters
        ----------
        genotypes : np.ndarray
            Shape (n_individuals, n_snps, 2) diploid genotype data
        n_populations : int
            Number of ancestral populations
        alpha_prior : float
            Dirichlet alpha parameter for admixture proportions
        allele_freq_prior : Tuple[float, float]
            Beta (alpha, beta) parameters for allele frequency priors
        """
        self.genotypes = genotypes
        self.n_individuals, self.n_snps, _ = genotypes.shape
        self.n_populations = n_populations
        self.alpha_prior = alpha_prior
        self.allele_freq_prior = allele_freq_prior
        self.model = None
        self.trace = None
        
    def build_model(self) -> pm.Model:
        """Build the PyMC model."""
        with pm.Model() as model:
            # Admixture proportions for each individual
            # Shape: (n_individuals, n_populations)
            admixture = pm.Dirichlet(
                "admixture",
                a=np.ones(self.n_populations) * self.alpha_prior,
                shape=(self.n_individuals, self.n_populations),
            )
            
            # Allele frequencies for each population and SNP
            # Shape: (n_populations, n_snps)
            allele_freq = pm.Beta(
                "allele_freq",
                alpha=self.allele_freq_prior[0],
                beta=self.allele_freq_prior[1],
                shape=(self.n_populations, self.n_snps),
            )
            
            # For each individual and SNP, compute the probability of allele 1
            # This is a weighted average over populations
            p_allele = pm.math.dot(admixture, allele_freq)
            
            # Observed genotypes
            # We model each allele independently
            for allele_idx in range(2):
                genotype_obs = pm.Bernoulli(
                    f"genotype_allele_{allele_idx}",
                    p=p_allele,
                    observed=self.genotypes[:, :, allele_idx],
                    shape=(self.n_individuals, self.n_snps),
                )
            
            self.model = model
            return model
    
    def fit(
        self,
        n_samples: int = 2000,
        n_chains: int = 4,
        n_tune: int = 1000,
        target_accept: float = 0.9,
        random_seed: Optional[int] = None,
        progressbar: bool = True,
    ) -> az.InferenceData:
        """
        Fit the model using MCMC sampling.
        
        Parameters
        ----------
        n_samples : int
            Number of samples to draw
        n_chains : int
            Number of MCMC chains
        n_tune : int
            Number of tuning/warmup samples
        target_accept : float
            Target acceptance probability for NUTS
        random_seed : int, optional
            Random seed for reproducibility
        progressbar : bool
            Whether to show progress bar
        
        Returns
        -------
        az.InferenceData
            ArviZ InferenceData object with sampling results
        """
        if self.model is None:
            self.build_model()
        
        with self.model:
            # Use NUTS sampler with careful initialization
            self.trace = pm.sample(
                draws=n_samples,
                chains=n_chains,
                tune=n_tune,
                target_accept=target_accept,
                random_seed=random_seed,
                progressbar=progressbar,
                return_inferencedata=True,
                init="adapt_diag",
            )
        
        return self.trace
    
    def get_posterior_means(self) -> Dict[str, np.ndarray]:
        """
        Extract posterior means from the trace.
        
        Returns
        -------
        Dict[str, np.ndarray]
            Dictionary with 'admixture' and 'allele_freq' posterior means
        """
        if self.trace is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        return {
            "admixture": self.trace.posterior["admixture"].mean(dim=["chain", "draw"]).values,
            "allele_freq": self.trace.posterior["allele_freq"].mean(dim=["chain", "draw"]).values,
        }
    
    def get_convergence_diagnostics(self) -> Dict:
        """
        Calculate convergence diagnostics.
        
        Returns
        -------
        Dict
            Dictionary with R-hat, ESS, and other diagnostics
        """
        if self.trace is None:
            raise ValueError("Model has not been fitted yet. Call fit() first.")
        
        summary = az.summary(self.trace, var_names=["admixture", "allele_freq"])
        
        return {
            "max_rhat": summary["r_hat"].max(),
            "min_ess_bulk": summary["ess_bulk"].min(),
            "min_ess_tail": summary["ess_tail"].min(),
            "mean_rhat": summary["r_hat"].mean(),
            "summary": summary,
        }


def run_pymc_analysis(
    genotypes: np.ndarray,
    n_populations: int = 3,
    n_chains: int = 4,
    n_samples: int = 2000,
    n_tune: int = 1000,
    seed: Optional[int] = None,
    verbose: bool = True,
) -> Dict:
    """
    Run complete PyMC analysis on genotype data.
    
    Parameters
    ----------
    genotypes : np.ndarray
        Shape (n_individuals, n_snps, 2) diploid genotype data
    n_populations : int
        Number of ancestral populations
    n_chains : int
        Number of MCMC chains
    n_samples : int
        Number of samples per chain
    n_tune : int
        Number of tuning samples
    seed : int, optional
        Random seed
    verbose : bool
        Whether to print progress
    
    Returns
    -------
    Dict
        Results dictionary containing:
        - trace: ArviZ InferenceData object
        - posterior_means: Dictionary of posterior means
        - diagnostics: Convergence diagnostics
        - model: The PyMC model object
    """
    if verbose:
        print(f"Building PyMC model with K={n_populations} populations...")
    
    # Initialize model
    model = AdmixtureModel(genotypes, n_populations)
    model.build_model()
    
    if verbose:
        print(f"Running MCMC with {n_chains} chains, {n_samples} samples each...")
    
    # Fit model
    trace = model.fit(
        n_samples=n_samples,
        n_chains=n_chains,
        n_tune=n_tune,
        random_seed=seed,
        progressbar=verbose,
    )
    
    # Extract results
    posterior_means = model.get_posterior_means()
    diagnostics = model.get_convergence_diagnostics()
    
    if verbose:
        print(f"\nConvergence diagnostics:")
        print(f"  Max R-hat: {diagnostics['max_rhat']:.3f}")
        print(f"  Min ESS (bulk): {diagnostics['min_ess_bulk']:.0f}")
        print(f"  Min ESS (tail): {diagnostics['min_ess_tail']:.0f}")
    
    return {
        "trace": trace,
        "posterior_means": posterior_means,
        "diagnostics": diagnostics,
        "model": model,
        "parameters": {
            "n_populations": n_populations,
            "n_chains": n_chains,
            "n_samples": n_samples,
            "n_tune": n_tune,
        },
    }


def extract_pymc_results(trace: az.InferenceData) -> Dict:
    """
    Extract and format results from PyMC trace.
    
    Parameters
    ----------
    trace : az.InferenceData
        ArviZ InferenceData object from PyMC sampling
    
    Returns
    -------
    Dict
        Formatted results including:
        - admixture_mean: Mean admixture proportions
        - admixture_std: Standard deviation of admixture
        - allele_freq_mean: Mean allele frequencies
        - credible_intervals: 95% credible intervals
    """
    # Extract admixture proportions
    admixture_samples = trace.posterior["admixture"]
    admixture_mean = admixture_samples.mean(dim=["chain", "draw"]).values
    admixture_std = admixture_samples.std(dim=["chain", "draw"]).values
    
    # Calculate 95% credible intervals
    admixture_ci = np.percentile(
        admixture_samples.values.reshape(-1, *admixture_samples.shape[2:]),
        [2.5, 97.5],
        axis=0
    )
    
    # Extract allele frequencies
    allele_freq_samples = trace.posterior["allele_freq"]
    allele_freq_mean = allele_freq_samples.mean(dim=["chain", "draw"]).values
    allele_freq_std = allele_freq_samples.std(dim=["chain", "draw"]).values
    
    return {
        "admixture_mean": admixture_mean,
        "admixture_std": admixture_std,
        "admixture_ci_lower": admixture_ci[0],
        "admixture_ci_upper": admixture_ci[1],
        "allele_freq_mean": allele_freq_mean,
        "allele_freq_std": allele_freq_std,
        "n_samples": admixture_samples.shape[0] * admixture_samples.shape[1],
    }


def run_multiple_chains_diagnostic(
    genotypes: np.ndarray,
    n_populations_list: List[int] = [2, 3, 4],
    n_replicates: int = 3,
) -> pd.DataFrame:
    """
    Run model with different K values for model selection.
    
    Parameters
    ----------
    genotypes : np.ndarray
        Genotype data
    n_populations_list : List[int]
        List of K values to test
    n_replicates : int
        Number of replicate runs per K
    
    Returns
    -------
    pd.DataFrame
        Results comparing different K values
    """
    import pandas as pd
    
    results = []
    
    for K in n_populations_list:
        for rep in range(n_replicates):
            print(f"Running K={K}, replicate {rep+1}/{n_replicates}")
            
            result = run_pymc_analysis(
                genotypes,
                n_populations=K,
                n_chains=2,
                n_samples=1000,
                verbose=False,
                seed=rep,
            )
            
            # Calculate WAIC/LOO for model comparison
            with result["model"].model:
                waic = az.waic(result["trace"])
                loo = az.loo(result["trace"])
            
            results.append({
                "K": K,
                "replicate": rep,
                "waic": waic.waic,
                "loo": loo.loo,
                "max_rhat": result["diagnostics"]["max_rhat"],
                "min_ess": result["diagnostics"]["min_ess_bulk"],
            })
    
    return pd.DataFrame(results)


if __name__ == "__main__":
    # Test with small example
    from data_generation import generate_triangle_model_data
    
    print("Generating test data...")
    data = generate_triangle_model_data(
        n_individuals=50,
        n_snps=20,
        n_populations=3,
        seed=42
    )
    
    print("Running PyMC analysis...")
    results = run_pymc_analysis(
        data["genotypes"],
        n_populations=3,
        n_chains=2,
        n_samples=500,
        n_tune=500,
        seed=42
    )
    
    print("\nPosterior mean admixture proportions (first 5 individuals):")
    print(results["posterior_means"]["admixture"][:5])
