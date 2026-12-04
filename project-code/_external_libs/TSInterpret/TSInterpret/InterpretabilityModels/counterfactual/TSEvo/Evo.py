import random
import time

import numpy as np
from deap import algorithms, base, creator, tools
from deap.benchmarks.tools import convergence, diversity, hypervolume

import TSInterpret.InterpretabilityModels.counterfactual.TSEvo.EvoUtils as EvoUtils
from TSInterpret.InterpretabilityModels.counterfactual.TSEvo.EvoUtils import (
    clone_individual,
    create_logbook,
    create_mstats,
    eval,
    evaluate_pop,
    pareto_eq,
    recombine,
)
from TSInterpret.InterpretabilityModels.counterfactual.TSEvo.Problem import (
    MultiObjectiveCounterfactuals,
)

log = False

MUT_TYPES = ["freq", "auth", "mean"]


class EvolutionaryOptimization:
    def __init__(
        self,
        model,
        observation_x,
        original_y,
        target_y,
        reference_set,
        neighborhood,
        window,
        channels,
        backend,
        transformer="authentic_opposing_information",
        epochs=500,
        verbose=0,
        mode="feat",
    ):
        """
        Initialization of Optimization Algorithm
        Args:
            model: Keras or Tensorflow Model.
            original_x (np.array): Original instance.
            original_y (np.array): Classification Probability of instance.
            target_y (int): Class to be targeted.
            reference_set (np.array): Additional Data.
            neighborhood (np.array): NOT IN USE.
            window(int): size of window.
            channels(int): # Channels.
            backend (str): torch or tensorflow
            transformer(str): mutation to use
        """

        # number of individuals to select for the next generation
        self.MU = 100
        # number of generations
        self.NGEN = epochs  # 500
        # number of children to produce at each generation
        # TODO not in use
        # self.LAMBDA = 200
        # prob that an offspring produced by crossover
        self.CXPB = 0.9
        # prob that an offspring produced by mutation
        self.MUTPB = 0.6  # 0.6
        # print('Create MOP')
        # self.neighborhood=neighborhood

        self.verbose = verbose
        self.mop = MultiObjectiveCounterfactuals(
            model,
            observation_x,
            original_y,
            target_y,
            reference_set,
            neighborhood,
            window,
            backend,
            channels,
            mode=mode,
        )
        # print('Finished Create MOP')
        """Create types"""
        creator.create("FitnessMin", base.Fitness, weights=(-1.0, -1.0, -1.0))
        # print('Channels', channels)
        if channels == 1:
            creator.create(
                "Individual",
                list,
                fitness=creator.FitnessMin,
                window=np.random.randint(
                    1, 0.5 * np.array(observation_x).reshape(-1).shape[0]
                ),
                channels=np.ones(channels),
                mutation=None,
            )
        else:
            creator.create(
                "Individual",
                list,
                fitness=creator.FitnessMin,
                window=np.random.randint(
                    1, 0.5 * np.array(observation_x).reshape(channels, -1).shape[1]
                ),
                channels=np.ones(channels),
                mutation=None,
            )
            if self.verbose == 1:
                self.verbose = 2
        self.toolbox = base.Toolbox()

        def init_pop():
            if len(neighborhood) > 1:
                index = np.random.choice(neighborhood.shape[0], 1)
                neig = list(neighborhood[index])
                neig = np.asarray(neig, dtype=np.float64)
            else:
                neig = np.asarray(observation_x, dtype=np.float64).reshape(channels, -1)
            return neig

        self.toolbox.register(
            "individual", tools.initIterate, creator.Individual, init_pop
        )
        self.toolbox.register(
            "population", tools.initRepeat, list, self.toolbox.individual
        )
        self.toolbox.register("clone", clone_individual)
        self.toolbox.register("select", tools.selNSGA2)
        self.toolbox.register("evaluate", eval, mop=self.mop, return_values_of=["F"])
        self.toolbox.decorate("evaluate", tools.DeltaPenality(self.mop.feasible, 1.0))
        if self.mop.backend == "PYT":
            self.toolbox.register("evaluate_batch", self.mop.evaluate_batch)
        self.toolbox.register("mate", recombine)

        # Precompute mutation data
        extra_kwargs = {}
        if transformer in ('mutate_both', 'mutate_mean'):
            extra_kwargs['ref_mean'] = reference_set.mean(axis=0)
            extra_kwargs['ref_std'] = reference_set.std(axis=0)
        if transformer in ('mutate_both', 'frequency_band_mapping'):
            from scipy.fft import rfft
            extra_kwargs['ref_fft'] = rfft(np.array(reference_set))
        self.toolbox.register(
            "mutate", getattr(EvoUtils, transformer),
            reference_set=reference_set, **extra_kwargs
        )

    def run(self):
        """
        Runs the optimization
        Returns:
            [deap.Individual, deap.logbook]: Return the Best Individual and Logbook Info.
        """

        pop = self.toolbox.population(n=self.MU)
        window = []
        mutation = []
        for ind in pop:
            ind.window = np.random.randint(1, 0.5 * np.array(ind).shape[1])
            ind.mutation = random.choice(MUT_TYPES)

        best = tools.HallOfFame(1, similar=pareto_eq)

        # evaluate init population

        pop = evaluate_pop(pop, self.toolbox)

        pop = self.toolbox.select(pop, self.MU)

        rf = [1.0, 1.0, 1.0]
        gen = 0

        timestr = time.strftime("%Y%m%d-%H%M%S")
        if log:
            log_file = open("log" + timestr + ".txt", "w")

        mstats = create_mstats()
        logbook = create_logbook()

        record = mstats.compile(pop)
        logbook.record(gen=0, evals=len(pop), **record)
        while gen < self.NGEN:
            offspring = tools.selTournamentDCD(pop, len(pop))
            offspring = algorithms.varAnd(
                offspring, self.toolbox, cxpb=self.CXPB, mutpb=self.MUTPB
            )

            offspring = evaluate_pop(offspring, self.toolbox)
            # NSGA

            pop = self.toolbox.select(offspring + pop, self.MU)

            """Logging Section"""
            if log:
                log_file.write(
                    str(gen)
                    + ","
                    # str(f) + ',' +
                    + str(hypervolume(pop, rf))
                    + ","
                    # str(hypervolume(pop)) + ',' +
                    + str(diversity(pop, [0, 0, 0], rf))
                    + ","
                    + str(convergence(pop, [[0, 0, 0]]))
                    + "\n"
                )

            record = mstats.compile(pop)
            logbook.record(gen=gen, evals=len(pop), **record)
            best.update(pop)
            if self.verbose != 0:
                print(logbook.stream)
            gen = gen + 1

            if self.verbose == 2 and pop[0].mutation is not None:
                mean = 0
                freq = 0
                auth = 0
                for ind in pop:
                    if ind.mutation == "freq":
                        freq += 1
                    elif ind.mutation == "auth":
                        auth += 1
                    elif ind.mutation == "mean":
                        mean += 1
                mutation.append([freq, auth, mean])
            if self.verbose == 2:
                add = []
                for ind in pop:
                    add.append(ind.window)
                window.append([np.mean(add), np.std(add)])

        for item in best:
            label, output = self.mop.predict(np.array([item]), full=True)
            item.output = output

        if self.verbose == 2:
            return best, logbook, window, mutation

        return best, best[0].output
