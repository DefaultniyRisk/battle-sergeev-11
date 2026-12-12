import numpy as np

class Budget:
    def __init__(self, f, bounds, max_nfe):
        self.f = f
        self.bounds = np.asarray(bounds, dtype=float)
        if self.bounds.shape != (2, 2):
            raise ValueError("Ожидаются границы двух переменных")
        self.lower = self.bounds[:, 0]
        self.upper = self.bounds[:, 1]
        self.width = self.upper - self.lower
        if not np.all(np.isfinite(self.bounds)):
            raise ValueError("Границы должны быть конечными")
        if np.any(self.width <= 0):
            raise ValueError("Некорректные границы")
        self.max_nfe = int(max_nfe)
        if self.max_nfe <= 0:
            raise ValueError("Бюджет должен быть положительным")
        self.nfe = 0
        self.best_x = None
        self.best_f = float("inf")
        self.history = []
        self.trajectory = []
        self.switches = []
        self.snapshots = []

    @property
    def remaining(self):
        return self.max_nfe - self.nfe

    def project(self, x):
        return np.clip(
            np.asarray(x, dtype=float),
            self.lower,
            self.upper
        )

    def evaluate(self, x):
        if self.remaining <= 0:
            raise RuntimeError("Бюджет вычислений исчерпан")
        x = self.project(x)
        self.nfe += 1
        value = float(self.f(x.copy()))
        if not np.isfinite(value):
            value = float("inf")
        if self.best_x is None or value < self.best_f:
            self.best_f = value
            self.best_x = x.copy()
            self.trajectory.append({
                "nfe": self.nfe,
                "x": x.copy(),
                "f": value
            })
        self.history.append(self.best_f)

        return x, value

    def snapshot(self, population, method):
        self.snapshots.append({
            "nfe": self.nfe,
            "method": method,
            "population": np.asarray(
                population, dtype=float
            ).copy()
        })

    def switch(self, method):
        self.switches.append({
            "nfe": self.nfe,
            "method": method
        })

    def result(self):
        return {
            "x": self.best_x.copy(),
            "f": self.best_f,
            "nfe": self.nfe,
            "history": self.history,
            "trajectory": self.trajectory,
            "switches": self.switches,
            "snapshots": self.snapshots
        }

class ABC:
    def __init__(self, budget, rng, pop=30, limit=60):
        self.budget = budget
        self.rng = rng
        self.pop = min(int(pop), budget.remaining)
        self.limit = int(limit)
        if self.pop < 1 or self.limit < 1:
            raise ValueError("Некорректные параметры ABC")
        self.population = np.zeros((self.pop, 2))
        self.values = np.full(self.pop, np.inf)
        self.trials = np.zeros(self.pop, dtype=int)
        self.cycles = 0
        for i in range(self.pop):
            x = self.rng.uniform(
                self.budget.lower,
                self.budget.upper
            )
            self.population[i], self.values[i] = (
                self.budget.evaluate(x)
            )

    def search_source(self, i):
        if self.pop < 2:
            candidate = self.rng.uniform(
                self.budget.lower,
                self.budget.upper
            )
        else:
            k = int(self.rng.integers(self.pop - 1))
            if k >= i:
                k += 1
            j = int(self.rng.integers(2))
            phi = self.rng.uniform(-1, 1)
            candidate = self.population[i].copy()
            candidate[j] += phi * (
                self.population[i, j]
                - self.population[k, j]
            )
        candidate, value = self.budget.evaluate(candidate)
        if value < self.values[i]:
            self.population[i] = candidate
            self.values[i] = value
            self.trials[i] = 0
        else:
            self.trials[i] += 1

    def rank_probabilities(self):
        _, inverse, counts = np.unique(
            self.values,
            return_inverse=True,
            return_counts=True
        )
        starts = np.cumsum(counts) - counts
        ranks = starts + (counts - 1) / 2
        weights = self.pop - ranks[inverse]

        return weights / np.sum(weights)

    def scout(self, i):
        x = self.rng.uniform(
            self.budget.lower,
            self.budget.upper
        )
        self.population[i], self.values[i] = (
            self.budget.evaluate(x)
        )
        self.trials[i] = 0

    def step(self, end_nfe=None):
        if end_nfe is None:
            end_nfe = self.budget.max_nfe
        end_nfe = min(end_nfe, self.budget.max_nfe)
        for i in range(self.pop):
            if self.budget.nfe >= end_nfe:
                return
            self.search_source(i)
        probabilities = self.rank_probabilities()
        for _ in range(self.pop):
            if self.budget.nfe >= end_nfe:
                return
            i = int(self.rng.choice(
                self.pop,
                p=probabilities
            ))
            self.search_source(i)
        for i in range(self.pop):
            if self.budget.nfe >= end_nfe:
                return
            if self.trials[i] >= self.limit:
                self.scout(i)
        self.cycles += 1

def optimize_abc(f, bounds, max_nfe=10000,
                 seed=None, constraints=None,
                 pop=30, limit=60):
    if constraints:
        raise ValueError("Ограничения g(x) не поддерживаются")
    rng = np.random.default_rng(seed)
    budget = Budget(f, bounds, max_nfe)
    budget.switch("ABC")
    colony = ABC(budget, rng, pop, limit)
    budget.snapshot(colony.population, "ABC")
    checkpoints = [
        max_nfe // 3,
        2 * max_nfe // 3
    ]
    while budget.remaining > 0:
        colony.step()
        while checkpoints and budget.nfe >= checkpoints[0]:
            budget.snapshot(colony.population, "ABC")
            checkpoints.pop(0)
    budget.snapshot(colony.population, "ABC")

    return budget.result()

def nelder_mead(budget, start, end_nfe=None,
                step=0.08, tol=1e-10,
                start_value=None, record_start=False):
    if end_nfe is None:
        end_nfe = budget.max_nfe
    end_nfe = min(end_nfe, budget.max_nfe)
    if not 0 < step <= 0.5 or tol <= 0:
        raise ValueError("Некорректные параметры NM")
    def available():
        return budget.nfe < end_nfe
    x = budget.project(start)
    if start_value is None:
        if not available():
            raise ValueError("Нет бюджета для NM")
        x, start_value = budget.evaluate(x)
    simplex = [x.copy()]
    values = [float(start_value)]
    for j in range(2):
        if not available():
            break
        vertex = x.copy()
        shift = step * budget.width[j]
        if vertex[j] + shift > budget.upper[j]:
            shift = -shift
        vertex[j] += shift
        vertex, value = budget.evaluate(vertex)
        simplex.append(vertex)
        values.append(value)
    simplex = np.array(simplex)
    values = np.array(values)
    if record_start:
        budget.snapshot(simplex, "NM")
    while len(simplex) == 3 and available():
        order = np.argsort(values)
        simplex = simplex[order]
        values = values[order]
        diameter = np.max(np.abs(
            (simplex[1:] - simplex[0]) / budget.width
        ))
        if diameter <= tol:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        worst = simplex[-1].copy()
        xr, fr = budget.evaluate(
            centroid + (centroid - worst)
        )
        if fr < values[0]:
            if available():
                xe, fe = budget.evaluate(
                    centroid + 2 * (xr - centroid)
                )
                if fe < fr:
                    xr, fr = xe, fe
            simplex[-1], values[-1] = xr, fr
        elif fr < values[-2]:
            simplex[-1], values[-1] = xr, fr
        else:
            if not available():
                break
            if fr < values[-1]:
                xc, fc = budget.evaluate(
                    centroid + 0.5 * (xr - centroid)
                )
                accepted = fc <= fr
            else:
                xc, fc = budget.evaluate(
                    centroid + 0.5 * (worst - centroid)
                )
                accepted = fc < values[-1]
            if accepted:
                simplex[-1], values[-1] = xc, fc
            else:
                for j in range(1, len(simplex)):
                    if not available():
                        break
                    simplex[j], values[j] = budget.evaluate(
                        simplex[0]
                        + 0.5 * (simplex[j] - simplex[0])
                    )
    best = int(np.argmin(values))

    return (
        simplex[best].copy(),
        float(values[best]),
        simplex
    )

def optimize_nm(f, bounds, max_nfe=10000,
                seed=None, constraints=None,
                step=0.08, tol=1e-10,
                restart_nfe=400):
    if constraints:
        raise ValueError("Ограничения g(x) не поддерживаются")
    if restart_nfe < 1:
        raise ValueError("Некорректный бюджет перезапуска")
    rng = np.random.default_rng(seed)
    budget = Budget(f, bounds, max_nfe)
    budget.switch("NM")
    checkpoints = [
        max_nfe // 3,
        2 * max_nfe // 3
    ]
    first = True
    while budget.remaining > 0:
        start = rng.uniform(
            budget.lower,
            budget.upper
        )
        _, _, simplex = nelder_mead(
            budget,
            start,
            end_nfe=budget.nfe + restart_nfe,
            step=step,
            tol=tol,
            record_start=first
        )
        first = False
        while checkpoints and budget.nfe >= checkpoints[0]:
            budget.snapshot(simplex, "NM")
            checkpoints.pop(0)
    budget.snapshot(simplex, "NM")

    return budget.result()

def optimize(f, bounds, max_nfe=10000,
             seed=None, constraints=None, **params):
    if constraints:
        raise ValueError("Ограничения g(x) не поддерживаются")
    pop = int(params.get("pop", 30))
    limit = int(params.get("limit", 60))
    period = int(params.get("period", 8))
    patience = int(params.get("patience", 4))
    local_nfe = int(params.get("local_nfe", 200))
    nm_fraction = float(params.get("nm_fraction", 0.2))
    step = float(params.get("step", 0.08))
    tol = float(params.get("tol", 1e-10))
    if (
        min(pop, limit, period, patience, local_nfe) < 1
        or not 0 <= nm_fraction < 1
        or not 0 < step <= 0.5
        or tol <= 0
    ):
        raise ValueError("Некорректные параметры гибрида")
    rng = np.random.default_rng(seed)
    budget = Budget(f, bounds, max_nfe)
    budget.switch("ABC")
    colony = ABC(budget, rng, pop, limit)
    budget.snapshot(colony.population, "ABC")
    nm_quota = int(budget.max_nfe * nm_fraction)
    reserve = min(local_nfe, nm_quota)
    abc_end = budget.max_nfe - reserve
    nm_used = 0
    since_nm = 0
    stagnant = 0
    first_nm = True

    def refine(cap, final=False):
        nonlocal nm_used, first_nm
        if cap < 2:
            return
        i = int(np.argmin(colony.values))
        if final:
            start = budget.best_x.copy()
            value = budget.best_f
        else:
            start = colony.population[i].copy()
            value = colony.values[i]
        if first_nm:
            budget.snapshot(colony.population, "ABC")
        budget.switch("NM")
        before = budget.nfe
        x, v, simplex = nelder_mead(
            budget,
            start,
            end_nfe=before + cap,
            step=step,
            tol=tol,
            start_value=value
        )
        nm_used += budget.nfe - before
        if v < colony.values[i]:
            colony.population[i] = x
            colony.values[i] = v
            colony.trials[i] = 0
        if first_nm:
            budget.snapshot(simplex, "NM")
            first_nm = False
        if budget.remaining > 0:
            budget.switch("ABC")
    while budget.nfe < abc_end:
        old = budget.best_f
        colony.step(end_nfe=abc_end)
        since_nm += 1
        if budget.best_f < old - 1e-12 * max(1.0, abs(old)):
            stagnant = 0
        else:
            stagnant += 1
        cap = min(
            local_nfe,
            nm_quota - reserve - nm_used,
            abc_end - budget.nfe
        )
        if cap >= 2 and (
            since_nm >= period or stagnant >= patience
        ):
            refine(cap)
            since_nm = 0
            stagnant = 0
    refine(
        min(
            reserve,
            nm_quota - nm_used,
            budget.remaining
        ),
        final=True
    )
    while budget.remaining > 0:
        colony.step()
    budget.snapshot(colony.population, "ABC")
    result = budget.result()
    result["nm_nfe"] = nm_used
    result["abc_nfe"] = budget.nfe - nm_used

    return result


