import numpy as np

def goldstein_price(x):
    a, b = x
    p = 1 + (a + b + 1)**2 * (
        19 - 14*a + 3*a**2 - 14*b
        + 6*a*b + 3*b**2
    )
    q = 30 + (2*a - 3*b)**2 * (
        18 - 32*a + 12*a**2 + 48*b
        - 36*a*b + 27*b**2
    )

    return p * q

def rastrigin(x):
    x = np.asarray(x)

    return 10 * len(x) + np.sum(
        x**2 - 10 * np.cos(2 * np.pi * x)
    )

def rosenbrock(x):
    a, b = x

    return (1 - a)**2 + 100 * (b - a**2)**2

def ackley(x):
    x = np.asarray(x)

    return (
        -20 * np.exp(-0.2 * np.sqrt(np.mean(x**2)))
        - np.exp(np.mean(np.cos(2 * np.pi * x)))
        + 20 + np.e
    )

def himmelblau(x):
    a, b = x

    return (a**2 + b - 11)**2 + (a + b**2 - 7)**2

FUNCTIONS = {
    "goldstein_price": {
        "f": goldstein_price,
        "bounds": [(-2, 2), (-2, 2)],
        "f_star": 3.0
    },

    "rastrigin": {
        "f": rastrigin,
        "bounds": [(-5.12, 5.12), (-5.12, 5.12)],
        "f_star": 0.0
    },

    "rosenbrock": {
        "f": rosenbrock,
        "bounds": [(-2, 2), (-1, 3)],
        "f_star": 0.0
    },

    "ackley": {
        "f": ackley,
        "bounds": [(-5, 5), (-5, 5)],
        "f_star": 0.0
    },

    "himmelblau": {
        "f": himmelblau,
        "bounds": [(-5, 5), (-5, 5)],
        "f_star": 0.0
    }
}

if __name__ == "__main__":
    print("ПРОВЕРКА ТЕСТОВЫХ ФУНКЦИЙ")
    print("Goldstein-Price:", goldstein_price([0, -1]))
    print("Rastrigin:", rastrigin([0, 0]))
    print("Rosenbrock:", rosenbrock([1, 1]))
    print("Ackley:", round(ackley([0, 0]), 12))
    print("Himmelblau:", himmelblau([3, 2]))
