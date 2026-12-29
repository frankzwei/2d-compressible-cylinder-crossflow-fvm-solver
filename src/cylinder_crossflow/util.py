from numpy.typing import NDArray

import numpy as np


def _validate_scalar_float(
	value: object,
	name: str,
	min_limit: float | None = None,
	max_limit: float | None = None,
	*,
	inclusive: bool = False
) -> None:
	if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
		raise TypeError(f"{name.capitalize()} must be a scalar real number, got {type(value).__name__}")

	if not np.isfinite(value):
		raise ValueError(f"{name.capitalize()} must be finite")

	if min_limit is not None and (value < min_limit if inclusive else value <= min_limit):
		comparison = "greater than or equal to" if inclusive else "greater than"
		raise ValueError(f"{name.capitalize()} must be {comparison} {min_limit}: {value}")

	if max_limit is not None and (value > max_limit if inclusive else value >= max_limit):
		comparison = "less than or equal to" if inclusive else "less than"
		raise ValueError(f"{name.capitalize()} must be {comparison} {max_limit}: {value}")

def _validate_positive(value: NDArray[np.float64], name: str) -> None:
	if np.any(mask := value <= 0):
		raise ValueError(f"Non-positive {name} at cell(s): {np.flatnonzero(mask)}, {name}: {value[mask]}")

def _validate_positive_finite(value: NDArray[np.float64], name: str) -> None:
	if np.any(mask := ~np.isfinite(value)):
		raise ValueError(f"Non-finite {name} at cell(s): {np.flatnonzero(mask)}")

	_validate_positive(value, name)