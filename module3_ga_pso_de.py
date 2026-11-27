"""
Module 3 - Genetic Algorithm, PSO, Differential Evolution (Experiments 1-10)
Requires: numpy, matplotlib   (Experiment 10 also needs: pip install deap)
Run all:      python module3_ga_pso_de.py
Run one:      python module3_ga_pso_de.py 6
"""
import random
import sys
import numpy as np
import matplotlib.pyplot as plt

random.seed(42)
np.random.seed(42)


# ---------------------------------------------------------------------------
# Experiment 1: Population creation and encoding methods
# ---------------------------------------------------------------------------
def binary_individual(n_bits):
    return [random.randint(0, 1) for _ in range(n_bits)]


def integer_individual(n_genes, low, high):
    return [random.randint(low, high) for _ in range(n_genes)]


def real_individual(n_genes, low, high):
    return [random.uniform(low, high) for _ in range(n_genes)]


def permutation_individual(n_genes):
    ind = list(range(n_genes))
    random.shuffle(ind)
    return ind


def create_population(size, individual_fn, *args):
    return [individual_fn(*args) for _ in range(size)]


def exp1():
    print("\n=== Experiment 1: Encoding methods ===")
    print("Binary      :", create_population(3, binary_individual, 8))
    print("Integer     :", create_population(3, integer_individual, 5, 0, 9))
    print("Real-valued :", [[round(g, 2) for g in ind]
                            for ind in create_population(3, real_individual, 4, -5, 5)])
    print("Permutation :", create_population(3, permutation_individual, 6))


# ---------------------------------------------------------------------------
# Experiment 2: Fitness functions
# ---------------------------------------------------------------------------
def decode(bits, low=0.0, high=31.0):
    """Binary list -> real number in [low, high]."""
    value = int("".join(map(str, bits)), 2)
    return low + value * (high - low) / (2 ** len(bits) - 1)


def fitness_onemax(ind):
    return sum(ind)


def fitness_square(ind):
    x = decode(ind)           # maximise f(x) = x^2 on [0, 31]
    return x ** 2


def exp2():
    print("\n=== Experiment 2: Fitness function ===")
    pop = create_population(5, binary_individual, 5)
    for ind in pop:
        print(ind, "-> x =", round(decode(ind), 2),
              "| OneMax =", fitness_onemax(ind),
              "| x^2 =", round(fitness_square(ind), 2))


# ---------------------------------------------------------------------------
# Experiment 3: Selection methods
# ---------------------------------------------------------------------------
def roulette_selection(pop, fits, k):
    total = sum(fits)
    if total == 0:
        return random.choices(pop, k=k)
    return random.choices(pop, weights=[f / total for f in fits], k=k)


def tournament_selection(pop, fits, k, tsize=3):
    chosen = []
    for _ in range(k):
        contenders = random.sample(range(len(pop)), tsize)
        winner = max(contenders, key=lambda i: fits[i])
        chosen.append(pop[winner])
    return chosen


def rank_selection(pop, fits, k):
    order = sorted(range(len(pop)), key=lambda i: fits[i])   # worst -> best
    ranks = [0] * len(pop)
    for r, i in enumerate(order, start=1):
        ranks[i] = r
    return random.choices(pop, weights=ranks, k=k)


def exp3():
    print("\n=== Experiment 3: Selection ===")
    pop = create_population(6, binary_individual, 5)
    fits = [fitness_square(i) for i in pop]
    for ind, f in zip(pop, fits):
        print(ind, round(f, 2))
    print("Roulette  :", roulette_selection(pop, fits, 3))
    print("Tournament:", tournament_selection(pop, fits, 3))
    print("Rank      :", rank_selection(pop, fits, 3))


# ---------------------------------------------------------------------------
# Experiment 4: Crossover
# ---------------------------------------------------------------------------
def single_point_crossover(p1, p2):
    pt = random.randint(1, len(p1) - 1)
    return p1[:pt] + p2[pt:], p2[:pt] + p1[pt:]


def two_point_crossover(p1, p2):
    a, b = sorted(random.sample(range(1, len(p1)), 2))
    return (p1[:a] + p2[a:b] + p1[b:],
            p2[:a] + p1[a:b] + p2[b:])


def uniform_crossover(p1, p2, prob=0.5):
    c1, c2 = p1[:], p2[:]
    for i in range(len(p1)):
        if random.random() < prob:
            c1[i], c2[i] = c2[i], c1[i]
    return c1, c2


def exp4():
    print("\n=== Experiment 4: Crossover ===")
    p1, p2 = [1] * 8, [0] * 8
    print("Parents      :", p1, p2)
    print("Single-point :", single_point_crossover(p1, p2))
    print("Two-point    :", two_point_crossover(p1, p2))
    print("Uniform      :", uniform_crossover(p1, p2))


# ---------------------------------------------------------------------------
# Experiment 5: Mutation
# ---------------------------------------------------------------------------
def bit_flip_mutation(ind, pm=0.1):
    return [1 - g if random.random() < pm else g for g in ind]


def swap_mutation(ind):
    ind = ind[:]
    i, j = random.sample(range(len(ind)), 2)
    ind[i], ind[j] = ind[j], ind[i]
    return ind


def gaussian_mutation(ind, pm=0.2, sigma=0.5):
    return [g + random.gauss(0, sigma) if random.random() < pm else g for g in ind]


def exp5():
    print("\n=== Experiment 5: Mutation ===")
    b = [0, 1, 0, 1, 1, 0, 0, 1]
    print("Bit-flip :", b, "->", bit_flip_mutation(b, 0.3))
    p = [0, 1, 2, 3, 4, 5]
    print("Swap     :", p, "->", swap_mutation(p))
    r = [1.0, 2.0, 3.0, 4.0]
    print("Gaussian :", r, "->", [round(x, 2) for x in gaussian_mutation(r, 0.8)])


# ---------------------------------------------------------------------------
# Experiments 6 & 7: Simple GA and convergence study
# ---------------------------------------------------------------------------
def simple_ga(fitness_fn, n_bits=10, pop_size=30, generations=40,
              pc=0.8, pm=0.02, elitism=True):
    pop = create_population(pop_size, binary_individual, n_bits)
    best_hist, avg_hist = [], []
    for g in range(generations):
        fits = [fitness_fn(i) for i in pop]
        best_hist.append(max(fits))
        avg_hist.append(sum(fits) / len(fits))
        elite = pop[fits.index(max(fits))][:]

        parents = tournament_selection(pop, fits, pop_size)
        offspring = []
        for i in range(0, pop_size, 2):
            p1, p2 = parents[i], parents[(i + 1) % pop_size]
            if random.random() < pc:
                c1, c2 = single_point_crossover(p1, p2)
            else:
                c1, c2 = p1[:], p2[:]
            offspring += [bit_flip_mutation(c1, pm), bit_flip_mutation(c2, pm)]
        pop = offspring[:pop_size]
        if elitism:
            pop[0] = elite
    fits = [fitness_fn(i) for i in pop]
    best = pop[fits.index(max(fits))]
    return best, max(fits), best_hist, avg_hist


def exp6():
    print("\n=== Experiment 6: Simple GA (maximise OneMax, 10 bits) ===")
    best, f, _, _ = simple_ga(fitness_onemax)
    print("Best individual:", best, "| fitness:", f)
    print("Maximise x^2 on [0,31]:")
    best, f, _, _ = simple_ga(fitness_square, n_bits=5, pop_size=20, generations=20)
    print("Best:", best, "x =", round(decode(best), 2), "f =", round(f, 2))


def exp7():
    print("\n=== Experiment 7: Convergence of GA ===")
    _, _, best_h, avg_h = simple_ga(fitness_onemax, n_bits=50, pop_size=40,
                                    generations=60)
    for g in range(0, 60, 10):
        print(f"Gen {g:2d}: best={best_h[g]}, avg={avg_h[g]:.2f}")
    plt.figure()
    plt.plot(best_h, label="Best fitness")
    plt.plot(avg_h, label="Average fitness")
    plt.xlabel("Generation"); plt.ylabel("Fitness")
    plt.title("GA Convergence (OneMax, 50 bits)")
    plt.legend(); plt.grid(True)
    plt.savefig("exp7_convergence.png", dpi=120)
    print("Saved plot: exp7_convergence.png")


# ---------------------------------------------------------------------------
# Experiment 8: Particle Swarm Optimization
# ---------------------------------------------------------------------------
def sphere(x):
    return float(np.sum(np.asarray(x) ** 2))


def pso(func, dim=2, n_particles=30, iters=100, bounds=(-10, 10),
        w=0.7, c1=1.5, c2=1.5):
    lo, hi = bounds
    pos = np.random.uniform(lo, hi, (n_particles, dim))
    vel = np.zeros((n_particles, dim))
    pbest = pos.copy()
    pbest_val = np.array([func(p) for p in pos])
    g = pbest[pbest_val.argmin()].copy()
    g_val = pbest_val.min()
    history = [g_val]
    for _ in range(iters):
        r1, r2 = np.random.rand(n_particles, dim), np.random.rand(n_particles, dim)
        vel = w * vel + c1 * r1 * (pbest - pos) + c2 * r2 * (g - pos)
        pos = np.clip(pos + vel, lo, hi)
        vals = np.array([func(p) for p in pos])
        better = vals < pbest_val
        pbest[better], pbest_val[better] = pos[better], vals[better]
        if pbest_val.min() < g_val:
            g_val = pbest_val.min()
            g = pbest[pbest_val.argmin()].copy()
        history.append(g_val)
    return g, g_val, history


def exp8():
    print("\n=== Experiment 8: PSO (minimise sphere function) ===")
    best, val, hist = pso(sphere)
    print("Best position:", np.round(best, 5), "| value:", f"{val:.3e}")
    plt.figure()
    plt.semilogy(hist)
    plt.xlabel("Iteration"); plt.ylabel("Global best (log)")
    plt.title("PSO Convergence"); plt.grid(True)
    plt.savefig("exp8_pso.png", dpi=120)


# ---------------------------------------------------------------------------
# Experiment 9: Differential Evolution (DE/rand/1/bin)
# ---------------------------------------------------------------------------
def differential_evolution(func, dim=2, pop_size=30, iters=100,
                           bounds=(-10, 10), F=0.8, CR=0.9):
    lo, hi = bounds
    pop = np.random.uniform(lo, hi, (pop_size, dim))
    fit = np.array([func(p) for p in pop])
    history = [fit.min()]
    for _ in range(iters):
        for i in range(pop_size):
            idx = [j for j in range(pop_size) if j != i]
            a, b, c = pop[np.random.choice(idx, 3, replace=False)]
            mutant = np.clip(a + F * (b - c), lo, hi)            # mutation
            cross = np.random.rand(dim) < CR                      # crossover
            cross[np.random.randint(dim)] = True
            trial = np.where(cross, mutant, pop[i])
            f_trial = func(trial)
            if f_trial < fit[i]:                                  # selection
                pop[i], fit[i] = trial, f_trial
        history.append(fit.min())
    best = pop[fit.argmin()]
    return best, fit.min(), history


def exp9():
    print("\n=== Experiment 9: Differential Evolution (minimise sphere) ===")
    best, val, hist = differential_evolution(sphere)
    print("Best solution:", np.round(best, 5), "| value:", f"{val:.3e}")
    plt.figure()
    plt.semilogy(hist)
    plt.xlabel("Generation"); plt.ylabel("Best fitness (log)")
    plt.title("DE Convergence"); plt.grid(True)
    plt.savefig("exp9_de.png", dpi=120)


# ---------------------------------------------------------------------------
# Experiment 10: Complete GA system using DEAP
# Problem: minimise the Rastrigin function (real-coded, 5 variables)
# ---------------------------------------------------------------------------
def exp10():
    print("\n=== Experiment 10: GA with DEAP (Rastrigin minimisation) ===")
    try:
        from deap import base, creator, tools, algorithms
    except ImportError:
        print("DEAP not installed. Run: pip install deap")
        return

    DIM = 5

    def rastrigin(ind):
        return (10 * DIM + sum(x * x - 10 * np.cos(2 * np.pi * x) for x in ind),)

    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)

    tb = base.Toolbox()
    tb.register("attr_float", random.uniform, -5.12, 5.12)             # init
    tb.register("individual", tools.initRepeat, creator.Individual,
                tb.attr_float, DIM)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("evaluate", rastrigin)                                 # fitness
    tb.register("select", tools.selTournament, tournsize=3)            # selection
    tb.register("mate", tools.cxBlend, alpha=0.5)                      # crossover
    tb.register("mutate", tools.mutGaussian, mu=0, sigma=0.5, indpb=0.2)

    def clamp(ind):
        for i in range(len(ind)):
            ind[i] = min(max(ind[i], -5.12), 5.12)

    pop = tb.population(n=100)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)
    stats.register("avg", np.mean)
    stats.register("max", np.max)

    pop, log = algorithms.eaSimple(pop, tb, cxpb=0.7, mutpb=0.2, ngen=80,
                                   stats=stats, halloffame=hof, verbose=False)
    best = hof[0]
    clamp(best)
    print("Best individual:", [round(x, 4) for x in best])
    print("Best fitness   :", round(rastrigin(best)[0], 6))

    gens = log.select("gen")
    plt.figure()
    plt.plot(gens, log.select("min"), label="Min")
    plt.plot(gens, log.select("avg"), label="Avg")
    plt.xlabel("Generation"); plt.ylabel("Fitness (lower is better)")
    plt.title("DEAP GA Convergence - Rastrigin")
    plt.legend(); plt.grid(True)
    plt.savefig("exp10_deap.png", dpi=120)
    print("Saved plot: exp10_deap.png")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    experiments = {1: exp1, 2: exp2, 3: exp3, 4: exp4, 5: exp5,
                   6: exp6, 7: exp7, 8: exp8, 9: exp9, 10: exp10}
    chosen = [int(a) for a in sys.argv[1:]] or list(experiments)
    for n in chosen:
        experiments[n]()
