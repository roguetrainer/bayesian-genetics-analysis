"""Bayesian Genetics Analysis package for comparing PyMC and STRUCTURE."""

__version__ = "0.1.0"

from .data_generation import (
    generate_triangle_model_data,
    generate_genotype_matrix,
    save_genotype_data,
    load_genotype_data,
)

from .pymc_model import (
    AdmixtureModel,
    run_pymc_analysis,
    extract_pymc_results,
)

from .structure_runner import (
    StructureRunner,
    run_structure_analysis,
    parse_structure_output,
)

from .comparison import (
    compare_results,
    calculate_rmse,
    calculate_correlation,
    ComparisonResults,
)

from .visualization import (
    plot_admixture_barplot,
    plot_convergence_diagnostics,
    plot_comparison_scatter,
    create_triangle_plot,
)

__all__ = [
    "generate_triangle_model_data",
    "generate_genotype_matrix",
    "save_genotype_data",
    "load_genotype_data",
    "AdmixtureModel",
    "run_pymc_analysis",
    "extract_pymc_results",
    "StructureRunner",
    "run_structure_analysis",
    "parse_structure_output",
    "compare_results",
    "calculate_rmse",
    "calculate_correlation",
    "ComparisonResults",
    "plot_admixture_barplot",
    "plot_convergence_diagnostics",
    "plot_comparison_scatter",
    "create_triangle_plot",
]
