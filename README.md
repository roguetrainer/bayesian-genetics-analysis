# Bayesian Genetics Analysis: PyMC vs STRUCTURE

A comprehensive comparison of hierarchical Bayesian admixture models for genetic analysis using both PyMC and STRUCTURE software.

![BG](./img/Bayesian-genetics.png)

## Overview

This repository implements a **Simulated Three-Population Triangle Model** as a "Hello World" example for MCMC-based genetic admixture analysis. The project provides parallel implementations using:

- **PyMC**: Modern probabilistic programming framework with flexible model specification
- **STRUCTURE**: Classical genetic analysis software for population structure inference

## Features

- 🧬 Simulated genetic data generation with known ground truth
- 📊 Parallel implementations in PyMC and STRUCTURE
- 📈 Comprehensive comparison metrics and visualizations
- 🔬 Convergence diagnostics and model validation
- 📝 Detailed tutorials and documentation

## Model Description

### Three-Population Triangle Model

The model simulates genetic admixture among three ancestral populations arranged in a triangular configuration:

- **K=3 populations**: Representing distinct genetic clusters
- **200 individuals**: Mixed composition (40% pure ancestry, 20% admixed)
- **100 biallelic SNPs**: Single nucleotide polymorphisms
- **Symmetric admixture**: Equal migration rates between populations

### Real-world Examples
A common real-world example of a three-way admixed population is Hispanics/Latinos, who derive ancestry in various proportions from African, Native American, and European populations. This can be visualized using triangle plots, which illustrate the proportion of ancestry for each individual.

### Mathematical Framework

The hierarchical Bayesian model includes:

1. **Individual admixture proportions**: `q_i ~ Dirichlet(α)`
2. **Population allele frequencies**: `p_kj ~ Beta(a, b)`
3. **Population assignments**: `z_ij ~ Categorical(q_i)`
4. **Genotype observations**: `x_ija ~ Bernoulli(p[z_ij,j])`

## Installation

### Prerequisites

- Python 3.8+
- STRUCTURE 2.3.4 (download from [here](https://web.stanford.edu/group/pritchardlab/structure_software/release_versions/v2.3.4/html/structure.html))
- R 4.0+ (for visualization)

### Setup

```bash
# Clone the repository
git clone https://github.com/roguetrainer/bayesian-genetics-analysis.git
cd bayesian-genetics-analysis

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install Python dependencies
pip install -r requirements.txt

# Install R packages
Rscript scripts/install_R_packages.R

# Set up STRUCTURE (assuming downloaded to ~/software/)
export STRUCTURE_PATH=~/software/structure_kernel_src/structure
```

## Quick Start

### 1. Generate Simulated Data

```python
from src.data_generation import generate_triangle_model_data

# Generate data with known parameters
data = generate_triangle_model_data(
    n_individuals=200,
    n_snps=100,
    n_populations=3,
    seed=42
)
```

### 2. Run PyMC Analysis

```python
from src.pymc_model import run_pymc_analysis

results_pymc = run_pymc_analysis(
    data['genotypes'],
    n_populations=3,
    n_chains=4,
    n_samples=2000
)
```

### 3. Run STRUCTURE Analysis

```python
from src.structure_runner import run_structure_analysis

results_structure = run_structure_analysis(
    data['genotypes'],
    n_populations=3,
    burnin=10000,
    mcmc_reps=20000
)
```

### 4. Compare Results

```python
from src.comparison import compare_results

comparison = compare_results(
    results_pymc,
    results_structure,
    data['true_admixture']
)
comparison.plot_all()
```

## Citation

If you use this code in your research, please cite:

```bibtex
@software{bayesian_genetics_analysis,
  title = {Bayesian Genetics Analysis: PyMC vs STRUCTURE},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/roguetrainer/bayesian-genetics-analysis}
}
```

## License

MIT License - see [LICENSE](LICENSE) file for details.
