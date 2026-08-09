"""Definite integral by the Monte Carlo method, checked against quad.

Two estimators of the same integral are implemented, because they differ in
accuracy for the same number of samples:

* mean value (sample mean):  I ~ (b - a) * mean(f(x_i)), x_i ~ U(a, b).
  Standard error: (b - a) * s / sqrt(n), where s is the sample deviation of f.

* hit-or-miss (the geometric "grey area" formulation): points are thrown into
  the rectangle [a, b] x [0, ceiling] and the fraction landing under the curve
  estimates the area. Standard error: (b - a) * ceiling * sqrt(p(1-p)/n).

Both converge as 1/sqrt(n), but hit-or-miss throws away information - it only
records whether a point is below the curve, not how far below - so its variance
is larger. The demo measures that difference instead of asserting it.

The result is reported with a 95% confidence interval, and the comparison with
`scipy.integrate.quad` and with the exact antiderivative is expressed in
standard errors, not just in absolute difference.

Usage:
    python task2-monte-carlo-integral.py
    python task2-monte-carlo-integral.py --function sin --samples 1000000
    python task2-monte-carlo-integral.py --function gauss --save integral.png
"""

import argparse
import math

import numpy as np

try:
    from scipy.integrate import quad
except ImportError:                     # scipy is optional, the exact value is not
    quad = None

Z95 = 1.959963984540054                 # 97.5th percentile of the normal law


# ================================================================= functions
FUNCTIONS = {
    # name: (f, exact antiderivative F, default a, b, label)
    "x2": (lambda x: x ** 2,
           lambda x: x ** 3 / 3,
           0.0, 2.0, "f(x) = x²"),
    "sin": (np.sin,
            lambda x: -np.cos(x),
            0.0, math.pi, "f(x) = sin x"),
    "gauss": (lambda x: np.exp(-x ** 2),
              lambda x: math.sqrt(math.pi) / 2 * math.erf(x),
              0.0, 2.0, "f(x) = e^(-x²)"),
}


def exact_integral(name, a, b):
    """Exact value from the antiderivative: F(b) - F(a)."""
    _, antiderivative, _, _, _ = FUNCTIONS[name]
    return float(antiderivative(b) - antiderivative(a))


# ================================================================= estimators
def monte_carlo_mean(f, a, b, samples, rng):
    """Sample-mean estimator with its standard error.

    The integral is (b - a) times the average of f over the interval, and the
    average of a random sample estimates that. `ddof=1` keeps the variance
    estimate unbiased.
    """
    x = rng.uniform(a, b, samples)
    values = f(x)
    estimate = (b - a) * values.mean()
    error = (b - a) * values.std(ddof=1) / math.sqrt(samples)
    return float(estimate), float(error)


def monte_carlo_hit_or_miss(f, a, b, samples, rng, ceiling=None):
    """Geometric estimator: the share of points falling under the curve.

    `ceiling` is the height of the enclosing rectangle; it is taken from a
    coarse scan of f with a safety margin when not given. The function must be
    non-negative on [a, b] for this formulation to make sense.
    """
    if ceiling is None:
        scan = f(np.linspace(a, b, 1000))
        ceiling = float(scan.max()) * 1.05
        if ceiling <= 0:
            raise ValueError("hit-or-miss needs a non-negative function")

    x = rng.uniform(a, b, samples)
    y = rng.uniform(0.0, ceiling, samples)
    hits = int(np.count_nonzero(y <= f(x)))

    area = (b - a) * ceiling
    share = hits / samples
    estimate = area * share
    error = area * math.sqrt(share * (1 - share) / samples)
    return float(estimate), float(error), ceiling, hits


def confidence_interval(estimate, error, z=Z95):
    return estimate - z * error, estimate + z * error


# ================================================================== reporting
def report(name, estimate, error, reference):
    """Print an estimate with its interval and its distance to the reference."""
    low, high = confidence_interval(estimate, error)
    deviation = estimate - reference
    z_score = deviation / error if error else float("inf")
    inside = "так" if low <= reference <= high else "НІ"
    print(f"  {name:<24} {estimate:.6f} ± {Z95 * error:.6f}  "
          f"[{low:.6f}; {high:.6f}]")
    print(f"  {'':<24} відхилення {deviation:+.6f} = {z_score:+.2f} σ, "
          f"точне значення в межах інтервалу: {inside}")


def error_scaling(f, a, b, rng, sizes, reference, repeats=20):
    """Root-mean-square error of both estimators at growing sample sizes.

    A single run per size is too noisy to show a trend - the error is itself a
    random variable. Averaging over `repeats` independent runs estimates its
    typical magnitude, which is what should follow 1/sqrt(n).
    """
    rows = []
    for samples in sizes:
        mean_errors, hit_errors = [], []
        for _ in range(repeats):
            mean_estimate, _ = monte_carlo_mean(f, a, b, samples, rng)
            hit_estimate, _, _, _ = monte_carlo_hit_or_miss(f, a, b, samples, rng)
            mean_errors.append((mean_estimate - reference) ** 2)
            hit_errors.append((hit_estimate - reference) ** 2)
        rows.append((samples,
                     math.sqrt(sum(mean_errors) / repeats),
                     math.sqrt(sum(hit_errors) / repeats)))
    return rows


def print_scaling(rows, mean_sigma, hit_sigma, repeats):
    print(f"(середньоквадратична похибка за {repeats} незалежними прогонами)")
    print(f"{'вибірка':>10} {'середнє':>12} {'теорія':>10} "
          f"{'влучання':>12} {'теорія':>10}")
    for samples, mean_rmse, hit_rmse in rows:
        print(f"{samples:>10} {mean_rmse:>12.6f} "
              f"{mean_sigma / math.sqrt(samples):>10.6f} "
              f"{hit_rmse:>12.6f} {hit_sigma / math.sqrt(samples):>10.6f}")


# ==================================================================== drawing
def plot(f, a, b, label, rng, scaling, save_path=None, points=2000):
    """Left: the shaded area with sample points. Right: error decay vs 1/sqrt(n)."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    left = axes[0]
    margin = 0.25 * (b - a)
    grid = np.linspace(a - margin, b + margin, 400)
    left.plot(grid, f(grid), color="#D1495B", linewidth=2)

    shade = np.linspace(a, b, 400)
    left.fill_between(shade, f(shade), color="#8C8C8C", alpha=0.3)

    ceiling = float(f(np.linspace(a, b, 1000)).max()) * 1.05
    x = rng.uniform(a, b, points)
    y = rng.uniform(0, ceiling, points)
    under = y <= f(x)
    left.scatter(x[under], y[under], s=4, color="#1296F0", alpha=0.5,
                 label=f"під кривою ({under.sum()})")
    left.scatter(x[~under], y[~under], s=4, color="#F0A312", alpha=0.5,
                 label=f"над кривою ({(~under).sum()})")

    left.axvline(a, color="gray", linestyle="--")
    left.axvline(b, color="gray", linestyle="--")
    left.set_xlim(grid[0], grid[-1])
    left.set_ylim(0, ceiling * 1.05)
    left.set_xlabel("x")
    left.set_ylabel("f(x)")
    left.set_title(f"{label} на [{a:g}; {b:g}], точки: {points}")
    left.legend(loc="upper left")
    left.grid(alpha=0.3)

    right = axes[1]
    sizes = [row[0] for row in scaling]
    mean_errors = [row[1] for row in scaling]
    hit_errors = [row[2] for row in scaling]

    reference_line = [mean_errors[0] * math.sqrt(sizes[0] / size) for size in sizes]
    right.loglog(sizes, mean_errors, "o-", color="#1296F0", label="середнє значення")
    right.loglog(sizes, hit_errors, "s-", color="#F0A312", label="влучання/промах")
    right.loglog(sizes, reference_line, "--", color="#8C8C8C", label="масштаб 1/√n")
    right.set_xlabel("кількість точок")
    right.set_ylabel("середньоквадратична похибка")
    right.set_title("Збіжність методу Монте-Карло")
    right.legend()
    right.grid(which="both", alpha=0.3)

    figure.tight_layout()
    if save_path:
        figure.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(figure)
        print(f"\nГрафік збережено: {save_path}")
    else:
        plt.show()


# ====================================================================== demo
def parse_args():
    parser = argparse.ArgumentParser(
        description="Обчислення визначеного інтеграла методом Монте-Карло")
    parser.add_argument("--function", choices=sorted(FUNCTIONS), default="x2",
                        help="функція для інтегрування (типово x2)")
    parser.add_argument("-a", type=float, default=None, help="нижня межа")
    parser.add_argument("-b", type=float, default=None, help="верхня межа")
    parser.add_argument("-n", "--samples", type=int, default=1_000_000,
                        help="кількість точок (типово 1 000 000)")
    parser.add_argument("--seed", type=int, default=2026,
                        help="зерно генератора для відтворюваності")
    parser.add_argument("--save", default=None,
                        help="зберегти графік у файл замість показу вікна")
    parser.add_argument("--no-plot", action="store_true",
                        help="лише числа, без графіка")
    return parser.parse_args()


def main():
    args = parse_args()

    f, _, default_a, default_b, label = FUNCTIONS[args.function]
    a = default_a if args.a is None else args.a
    b = default_b if args.b is None else args.b
    rng = np.random.default_rng(args.seed)

    print("=== Завдання 2. Інтеграл методом Монте-Карло ===\n")
    print(f"{label},  межі [{a:g}; {b:g}],  точок: {args.samples},  "
          f"зерно: {args.seed}\n")

    analytic = exact_integral(args.function, a, b)
    print(f"Аналітично (F(b) - F(a)):  {analytic:.10f}")
    if quad is not None:
        quad_value, quad_error = quad(f, a, b)
        print(f"scipy.integrate.quad:      {quad_value:.10f} "
              f"(оцінка похибки {quad_error:.2e})")
        print(f"Розбіжність quad і аналітики: {abs(quad_value - analytic):.2e}")
    else:
        print("scipy не встановлено - порівняння лише з аналітичним значенням")

    print("\n--- Оцінки Монте-Карло (95% довірчий інтервал) ---")
    mean_estimate, mean_error = monte_carlo_mean(f, a, b, args.samples, rng)
    report("середнє значення", mean_estimate, mean_error, analytic)

    hit_estimate, hit_error, ceiling, hits = monte_carlo_hit_or_miss(
        f, a, b, args.samples, rng)
    report("влучання/промах", hit_estimate, hit_error, analytic)
    print(f"  {'':<24} прямокутник {(b - a):g} × {ceiling:.4f}, "
          f"влучань {hits} з {args.samples}")

    ratio = hit_error / mean_error if mean_error else float("inf")
    print(f"\n  Похибка методу влучань більша у {ratio:.2f} раза → для тієї самої "
          f"точності\n  йому потрібно приблизно в {ratio ** 2:.1f} раза більше точок.")

    print("\n--- Збіжність ---")
    repeats = 20
    sizes = [10 ** power for power in range(2, 7)]
    scaling = error_scaling(f, a, b, rng, sizes, analytic, repeats=repeats)
    # theoretical scale of the error at n = 1: sigma * (b - a), taken from the
    # standard errors measured above on args.samples points
    mean_sigma = mean_error * math.sqrt(args.samples)
    hit_sigma = hit_error * math.sqrt(args.samples)
    print_scaling(scaling, mean_sigma, hit_sigma, repeats)

    if not args.no_plot:
        plot(f, a, b, label, rng, scaling, save_path=args.save)


if __name__ == "__main__":
    main()
