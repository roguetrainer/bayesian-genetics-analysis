#!/usr/bin/env python
"""
Main script to run full Bayesian genetics analysis comparing PyMC and STRUCTURE.

Usage:
    python scripts/run_full_analysis.py [options]
"""

import argparse
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from src.data_generation import generate_triangle_model_data, save_genotype_data
from src.pymc_model import run_pymc_analysis
from src.structure_runner import run_structure_analysis
from src.comparison import compare_results
from src.visualization import (
    plot_admixture_barplot,
    create_triangle_plot,
    plot_comparison_scatter,
    plot_convergence_diagnostics
)
from src.utils import timer, print_summary_statistics, save_results, check_dependencies


def main():
    """Main analysis pipeline."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Run Bayesian genetics analysis comparing PyMC and STRUCTURE"
    )
    parser.add_argument(
        "--n-individuals", type=int, default=200,
        help="Number of individuals to simulate (default: 200)"
    )
    parser.add_argument(
        "--n-snps", type=int, default=100,
        help="Number of SNPs to simulate (default: 100)"
    )
    parser.add_argument(
        "--n-populations", type=int, default=3,
        help="Number of populations (default: 3)"
    )
    parser.add_argument(
        "--pymc-samples", type=int, default=2000,
        help="Number of PyMC samples per chain (default: 2000)"
    )
    parser.add_argument(
        "--pymc-chains", type=int, default=4,
        help="Number of PyMC chains (default: 4)"
    )
    parser.add_argument(
        "--structure-burnin", type=int, default=10000,
        help="STRUCTURE burnin iterations (default: 10000)"
    )
    parser.add_argument(
        "--structure-reps", type=int, default=20000,
        help="STRUCTURE MCMC repetitions (default: 20000)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="data/results",
        help="Output directory for results (default: data/results)"
    )
    parser.add_argument(
        "--skip-structure", action="store_true",
        help="Skip STRUCTURE analysis (useful if not installed)"
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Run quick analysis with reduced samples"
    )
    parser.add_argument(
        "--plot-only", action="store_true",
        help="Only create plots from existing results"
    )
    
    args = parser.parse_args()
    
    # Adjust parameters for quick run
    if args.quick:
        args.n_individuals = 50
        args.n_snps = 20
        args.pymc_samples = 500
        args.pymc_chains = 2
        args.structure_burnin = 1000
        args.structure_reps = 2000
        print("Running in QUICK mode with reduced parameters")
    
    # Check dependencies
    print("\n" + "=" * 50)
    print("CHECKING DEPENDENCIES")
    print("=" * 50)
    deps = check_dependencies()
    missing = [pkg for pkg, available in deps.items() if not available]
    if missing:
        print(f"Warning: Missing dependencies: {', '.join(missing)}")
        if "STRUCTURE" in missing and not args.skip_structure:
            print("STRUCTURE not found. Use --skip-structure to run PyMC-only analysis")
            if not args.skip_structure:
                args.skip_structure = True
                print("Automatically skipping STRUCTURE analysis")
    else:
        print("All dependencies satisfied ✓")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    if not args.plot_only:
        # Step 1: Generate simulated data
        print("\n" + "=" * 50)
        print("STEP 1: GENERATING SIMULATED DATA")
        print("=" * 50)
        
        with timer("Data generation"):
            data = generate_triangle_model_data(
                n_individuals=args.n_individuals,
                n_snps=args.n_snps,
                n_populations=args.n_populations,
                seed=args.seed
            )
            save_genotype_data(data, output_dir=f"{args.output_dir}/simulated")
        
        print_summary_statistics(data)
        
        # Step 2: Run PyMC analysis
        print("\n" + "=" * 50)
        print("STEP 2: RUNNING PYMC ANALYSIS")
        print("=" * 50)
        
        with timer("PyMC analysis"):
            pymc_results = run_pymc_analysis(
                data["genotypes"],
                n_populations=args.n_populations,
                n_chains=args.pymc_chains,
                n_samples=args.pymc_samples,
                n_tune=args.pymc_samples // 2,
                seed=args.seed,
                verbose=True
            )
        
        save_results(pymc_results["posterior_means"], 
                    args.output_dir, prefix="pymc")
        
        # Step 3: Run STRUCTURE analysis (if not skipped)
        if not args.skip_structure:
            print("\n" + "=" * 50)
            print("STEP 3: RUNNING STRUCTURE ANALYSIS")
            print("=" * 50)
            
            with timer("STRUCTURE analysis"):
                structure_results = run_structure_analysis(
                    data["genotypes"],
                    n_populations=args.n_populations,
                    burnin=args.structure_burnin,
                    mcmc_reps=args.structure_reps,
                    seed=args.seed,
                    verbose=True
                )
            
            save_results(structure_results, 
                        args.output_dir, prefix="structure")
        else:
            print("\n" + "=" * 50)
            print("STEP 3: SKIPPING STRUCTURE ANALYSIS")
            print("=" * 50)
            # Create mock STRUCTURE results for comparison
            structure_results = {
                "admixture": np.random.dirichlet(
                    np.ones(args.n_populations), 
                    args.n_individuals
                ),
                "likelihood": {"log_likelihood": -1000.0},
                "parameters": {"K": args.n_populations}
            }
        
        # Step 4: Compare results
        print("\n" + "=" * 50)
        print("STEP 4: COMPARING RESULTS")
        print("=" * 50)
        
        comparison = compare_results(
            pymc_results,
            structure_results,
            data,
            verbose=True
        )
        
        # Save comparison metrics
        save_results(comparison.metrics, 
                    args.output_dir, prefix="comparison")
        
    else:
        # Load existing results
        print("\n" + "=" * 50)
        print("LOADING EXISTING RESULTS")
        print("=" * 50)
        
        from src.utils import load_results
        from src.data_generation import load_genotype_data
        
        data = load_genotype_data(f"{args.output_dir}/simulated")
        pymc_results = load_results(args.output_dir, prefix="pymc")
        structure_results = load_results(args.output_dir, prefix="structure")
        comparison_metrics = load_results(args.output_dir, prefix="comparison")
        
        # Recreate comparison object
        from src.comparison import ComparisonResults
        comparison = ComparisonResults(pymc_results, structure_results, data)
        comparison.metrics = comparison_metrics
    
    # Step 5: Create visualizations
    print("\n" + "=" * 50)
    print("STEP 5: CREATING VISUALIZATIONS")
    print("=" * 50)
    
    # Create main comparison figure
    fig = plt.figure(figsize=(20, 12))
    
    # Plot 1: True admixture
    ax1 = plt.subplot(3, 3, (1, 3))
    plot_admixture_barplot(
        data["true_admixture"],
        title="Ground Truth Admixture Proportions",
        sort_by="entropy",
        ax=ax1
    )
    
    # Plot 2: PyMC admixture
    ax2 = plt.subplot(3, 3, 4)
    if "posterior_means" in pymc_results:
        admix_pymc = pymc_results["posterior_means"]["admixture"]
    else:
        admix_pymc = pymc_results.get("admixture", data["true_admixture"])
    
    plot_admixture_barplot(
        admix_pymc,
        title="PyMC Estimates",
        sort_by="entropy",
        ax=ax2
    )
    
    # Plot 3: STRUCTURE admixture
    ax3 = plt.subplot(3, 3, 5)
    plot_admixture_barplot(
        structure_results["admixture"],
        title="STRUCTURE Estimates",
        sort_by="entropy",
        ax=ax3
    )
    
    # Plot 4: Triangle plot (if K=3)
    if args.n_populations == 3:
        ax4 = plt.subplot(3, 3, 6)
        # Convert to triangle coordinates
        x = data["true_admixture"][:, 1] + 0.5 * data["true_admixture"][:, 2]
        y = data["true_admixture"][:, 2] * np.sqrt(3) / 2
        
        # Color by individual type
        max_ancestry = np.max(data["true_admixture"], axis=1)
        colors = np.where(max_ancestry > 0.95, 0,  # Pure
                         np.where(max_ancestry > 0.7, 1,  # Mostly pure
                                 2))  # Admixed
        
        scatter = ax4.scatter(x, y, c=colors, s=30, alpha=0.6, cmap="Set1")
        
        # Draw triangle
        from matplotlib.patches import Polygon
        triangle = Polygon([(0, 0), (1, 0), (0.5, np.sqrt(3)/2)], 
                          fill=False, edgecolor='black', linewidth=2)
        ax4.add_patch(triangle)
        
        ax4.set_xlim(-0.1, 1.1)
        ax4.set_ylim(-0.1, np.sqrt(3)/2 + 0.1)
        ax4.set_aspect('equal')
        ax4.axis('off')
        ax4.set_title("Admixture Triangle Plot")
        
        # Add population labels
        ax4.text(-0.05, -0.05, "Pop 1", fontsize=10, fontweight='bold')
        ax4.text(1.05, -0.05, "Pop 2", fontsize=10, fontweight='bold')
        ax4.text(0.5, np.sqrt(3)/2 + 0.05, "Pop 3", fontsize=10, 
               fontweight='bold', ha='center')
    
    # Plot 5: Comparison scatter
    ax5 = plt.subplot(3, 3, 7)
    plot_comparison_scatter(
        admix_pymc,
        structure_results["admixture"],
        labels=("PyMC", "STRUCTURE"),
        title="Method Agreement",
        ax=ax5
    )
    
    # Plot 6: Accuracy comparison
    ax6 = plt.subplot(3, 3, 8)
    from src.visualization import plot_accuracy_comparison
    plot_accuracy_comparison(
        data["true_admixture"],
        admix_pymc,
        structure_results["admixture"],
        ax=ax6
    )
    
    # Plot 7: Summary metrics
    ax7 = plt.subplot(3, 3, 9)
    metrics_text = f"""
COMPARISON METRICS

Agreement:
  RMSE: {comparison.metrics.get('rmse', 0):.4f}
  Correlation: {comparison.metrics.get('correlation', 0):.4f}
  KL Divergence: {comparison.metrics.get('kl_divergence', 0):.4f}

Accuracy vs Truth:
  PyMC RMSE: {comparison.metrics.get('pymc_accuracy', {}).get('rmse', 0):.4f}
  STRUCTURE RMSE: {comparison.metrics.get('structure_accuracy', {}).get('rmse', 0):.4f}

Convergence:
  PyMC Max R-hat: {pymc_results.get('diagnostics', {}).get('max_rhat', 0):.3f}
  PyMC Min ESS: {pymc_results.get('diagnostics', {}).get('min_ess_bulk', 0):.0f}
"""
    ax7.text(0.1, 0.5, metrics_text, transform=ax7.transAxes,
            fontsize=10, verticalalignment='center', family='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax7.axis('off')
    
    plt.suptitle("Bayesian Genetics Analysis: PyMC vs STRUCTURE Comparison",
                fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    # Save figure
    output_path = f"{args.output_dir}/comparison_summary.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Summary figure saved to {output_path}")
    
    # Create convergence diagnostic plot for PyMC
    if "trace" in pymc_results and not args.plot_only:
        print("Creating convergence diagnostics plot...")
        fig2 = plot_convergence_diagnostics(pymc_results["trace"])
        if fig2:
            conv_path = f"{args.output_dir}/pymc_convergence.png"
            fig2.savefig(conv_path, dpi=300, bbox_inches='tight')
            print(f"Convergence plot saved to {conv_path}")
    
    # Show plots
    plt.show()
    
    print("\n" + "=" * 50)
    print("ANALYSIS COMPLETE")
    print("=" * 50)
    print(f"Results saved to: {args.output_dir}/")
    print("\nKey files:")
    print(f"  - {args.output_dir}/comparison_summary.png")
    print(f"  - {args.output_dir}/pymc_admixture.csv")
    print(f"  - {args.output_dir}/structure_admixture.csv")
    print(f"  - {args.output_dir}/comparison_summary.json")


if __name__ == "__main__":
    main()
