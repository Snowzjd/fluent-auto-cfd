"""Optional NumPy/SciPy offline models. No solver, file or approval operations."""
from .multi import hypervolume_2d, hypervolume_improvement_2d, pareto_indices, recommend_multi
from .single import expected_improvement, recommend_single
from .surrogate import fit_gp, holdout_metrics

__all__ = [
    "expected_improvement", "fit_gp", "holdout_metrics", "hypervolume_2d",
    "hypervolume_improvement_2d", "pareto_indices", "recommend_multi", "recommend_single",
]
