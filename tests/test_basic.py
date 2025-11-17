"""
Basic tests for the bayesian-genetics-analysis package.
Run with: pytest tests/
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from src.data_generation import generate_triangle_model_data, generate_genotype_matrix
from src.utils import align_populations, validate_genotype_data


def test_data_generation():
    """Test data generation functions."""
    # Generate data
    data = generate_triangle_model_data(
        n_individuals=50,
        n_snps=20,
        n_populations=3,
        seed=42
    )
    
    # Check dimensions
    assert data["genotypes"].shape == (50, 20, 2)
    assert data["true_admixture"].shape == (50, 3)
    assert data["true_allele_freq"].shape == (3, 20)
    
    # Check admixture proportions sum to 1
    admix_sums = np.sum(data["true_admixture"], axis=1)
    np.testing.assert_allclose(admix_sums, 1.0, rtol=1e-10)
    
    # Check allele frequencies are in [0, 1]
    assert np.all(data["true_allele_freq"] >= 0)
    assert np.all(data["true_allele_freq"] <= 1)
    
    # Check genotypes are binary
    assert set(np.unique(data["genotypes"])).issubset({0, 1})


def test_genotype_matrix_conversion():
    """Test conversion from diploid to genotype matrix format."""
    # Create simple diploid genotypes
    genotypes = np.array([
        [[0, 0], [1, 1], [0, 1]],  # Individual 1
        [[1, 1], [0, 0], [1, 0]],  # Individual 2
    ])
    
    # Convert to matrix format
    matrix = generate_genotype_matrix(genotypes)
    
    # Check results
    expected = np.array([
        [0, 2, 1],  # Individual 1: 0+0=0, 1+1=2, 0+1=1
        [2, 0, 1],  # Individual 2: 1+1=2, 0+0=0, 1+0=1
    ])
    
    np.testing.assert_array_equal(matrix, expected)


def test_population_alignment():
    """Test population alignment for label switching."""
    n_ind, n_pop = 50, 3
    
    # Create reference admixture
    np.random.seed(42)
    reference = np.random.dirichlet(np.ones(n_pop), n_ind)
    
    # Create permuted version
    permutation = [2, 0, 1]
    target = reference[:, permutation]
    
    # Align populations
    aligned, found_perm = align_populations(reference, target)
    
    # Check alignment is correct
    np.testing.assert_allclose(reference, aligned, rtol=1e-10)
    assert found_perm == permutation


def test_genotype_validation():
    """Test genotype data validation."""
    # Valid diploid format
    genotypes_valid = np.random.randint(0, 2, size=(50, 20, 2))
    result = validate_genotype_data(genotypes_valid)
    assert result["valid"] == True
    assert result["format"] == "diploid"
    assert result["n_individuals"] == 50
    assert result["n_snps"] == 20
    
    # Valid matrix format
    genotypes_matrix = np.random.randint(0, 3, size=(50, 20))
    result = validate_genotype_data(genotypes_matrix)
    assert result["valid"] == True
    assert result["format"] == "matrix"
    
    # Invalid values
    genotypes_invalid = np.random.randint(0, 5, size=(50, 20))
    result = validate_genotype_data(genotypes_invalid)
    assert result["valid"] == False
    assert len(result["issues"]) > 0


def test_admixture_properties():
    """Test properties of generated admixture proportions."""
    data = generate_triangle_model_data(
        n_individuals=200,
        n_snps=100,
        n_populations=3,
        seed=42
    )
    
    admixture = data["true_admixture"]
    
    # Check all values are non-negative
    assert np.all(admixture >= 0)
    
    # Check all values are <= 1
    assert np.all(admixture <= 1)
    
    # Check each individual sums to 1
    sums = np.sum(admixture, axis=1)
    np.testing.assert_allclose(sums, 1.0, rtol=1e-10)
    
    # Check we have a mix of pure and admixed individuals
    max_ancestry = np.max(admixture, axis=1)
    n_pure = np.sum(max_ancestry > 0.95)
    n_admixed = np.sum(max_ancestry <= 0.7)
    
    assert n_pure > 0, "Should have some pure individuals"
    assert n_admixed > 0, "Should have some admixed individuals"


def test_pymc_model_import():
    """Test that PyMC model can be imported and initialized."""
    from src.pymc_model import AdmixtureModel
    
    # Create small test data
    genotypes = np.random.randint(0, 2, size=(10, 5, 2))
    
    # Initialize model
    model = AdmixtureModel(genotypes, n_populations=2)
    
    assert model.n_individuals == 10
    assert model.n_snps == 5
    assert model.n_populations == 2
    
    # Build model
    pm_model = model.build_model()
    assert pm_model is not None


if __name__ == "__main__":
    # Run basic tests
    print("Running basic tests...")
    
    test_data_generation()
    print("✓ Data generation test passed")
    
    test_genotype_matrix_conversion()
    print("✓ Genotype matrix conversion test passed")
    
    test_population_alignment()
    print("✓ Population alignment test passed")
    
    test_genotype_validation()
    print("✓ Genotype validation test passed")
    
    test_admixture_properties()
    print("✓ Admixture properties test passed")
    
    test_pymc_model_import()
    print("✓ PyMC model import test passed")
    
    print("\nAll tests passed! ✓")
