import math

SYMMETRY_TOLERANCE = 1e-9
CONDITION_LIMIT = 1e12


class NumericalError(ValueError):
    pass


def sparse(vector) -> list:
    return [(index, value) for index, value in enumerate(vector) if value != 0.0]


def dot_sparse(weights, sx) -> float:
    return sum(weights[index] * value for index, value in sx)


def condition(lower) -> float:
    pivots = [row[index] for index, row in enumerate(lower)]
    return (max(pivots) / min(pivots)) ** 2


def cholesky(matrix) -> list:
    size = len(matrix)
    if not all(math.isfinite(value) for row in matrix for value in row):
        raise NumericalError("matrix contains a non-finite entry")
    tolerance = SYMMETRY_TOLERANCE * max(1.0, *(abs(matrix[i][i]) for i in range(size)))
    if any(abs(matrix[i][j] - matrix[j][i]) > tolerance for i in range(size) for j in range(i)):
        raise NumericalError("matrix is not symmetric")
    lower = [[0.0] * size for _ in range(size)]
    for i in range(size):
        row = lower[i]
        for j in range(i + 1):
            other = lower[j]
            residual = matrix[i][j] - sum(row[k] * other[k] for k in range(j))
            if i == j:
                if not residual > 0.0:
                    raise NumericalError(f"matrix is not positive definite at pivot {i} ({residual:.3e})")
                row[i] = math.sqrt(residual)
            else:
                row[j] = residual / other[j]
    if condition(lower) > CONDITION_LIMIT:
        raise NumericalError(f"matrix is ill-conditioned ({condition(lower):.3e})")
    return lower


def solve_factored(lower, rhs) -> list:
    size = len(lower)
    forward = [0.0] * size
    for i in range(size):
        forward[i] = (rhs[i] - sum(lower[i][k] * forward[k] for k in range(i))) / lower[i][i]
    solution = [0.0] * size
    for i in reversed(range(size)):
        solution[i] = (forward[i] - sum(lower[k][i] * solution[k] for k in range(i + 1, size))) / lower[i][i]
    return solution
