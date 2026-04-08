from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
from pymoo.core.algorithm import Algorithm
from pymoo.core.evaluator import Evaluator
from pymoo.core.population import Population


def _iter_state_values(state: Any) -> list[Any]:
    if state is None:
        return []
    if isinstance(state, np.ndarray):
        if state.ndim == 0:
            return [state.item()]
        return state.tolist()
    if isinstance(state, (list, tuple)):
        return list(state)
    return [state]


@dataclass(slots=True)
class _IMSPopulationState:
    X: np.ndarray
    F: np.ndarray
    S: list[Any] | None
    population_size: int
    n_clusters: int
    generation_count: int
    nis: int
    active: bool
    rank0_f: np.ndarray | None = None


class MOGOMEAIMS(Algorithm):
    def __init__(
        self,
        smallest_population_size: int = 8,
        generation_base: int = 2,
        initial_n_clusters: int | None = None,
        archive_size_target: int | None = None,
        stop_when_front_is_covered: bool = False,
        max_populations: int = 20,
        seed: int | None = None,
        verbose: bool = False,
        save_history: bool = False,
        evaluator: Evaluator | None = None,
        **kwargs,
    ):
        if evaluator is None:
            evaluator = Evaluator(evaluate_values_of=["F", "S"])

        super().__init__(
            seed=seed,
            verbose=verbose,
            save_history=save_history,
            evaluator=evaluator,
            **kwargs,
        )

        self.smallest_population_size = int(smallest_population_size)
        self.generation_base = int(generation_base)
        self.initial_n_clusters = initial_n_clusters
        self.archive_size_target = archive_size_target
        self.stop_when_front_is_covered = bool(stop_when_front_is_covered)
        self.max_populations = int(max_populations)

        self._n_var: int | None = None
        self._n_obj: int | None = None
        self._n_eval_limit: int | None = None
        self._has_state_output = False
        self._eval_keys = ["F"]

        self._archive_x = np.empty((0, 0), dtype=bool)
        self._archive_f = np.empty((0, 0), dtype=float)
        self._archive_s: list[Any] | None = None
        self._archive_front_changed = False
        self._objective_discretization_in_effect = False
        self._objective_discretization: np.ndarray | None = None

        self._populations: list[_IMSPopulationState] = []
        self._representative_population_index: int | None = None

    @property
    def ims_diagnostics(self) -> dict[str, Any]:
        return {
            "initialized_population_sizes": [state.population_size for state in self._populations],
            "generation_counts": [state.generation_count for state in self._populations],
            "active_flags": [state.active for state in self._populations],
            "representative_population_index": self._representative_population_index,
        }

    def _setup(self, problem, **kwargs):
        if problem.n_obj < 2:
            raise ValueError("MOGOMEAIMS requires a multi-objective problem with n_obj >= 2.")

        if problem.n_ieq_constr > 0 or problem.n_eq_constr > 0:
            raise NotImplementedError("MOGOMEAIMS supports only unconstrained binary problems.")

        if self.smallest_population_size <= 0:
            raise ValueError("smallest_population_size must be positive.")
        if self.generation_base <= 1:
            raise ValueError("generation_base must be greater than 1.")
        if self.max_populations <= 0:
            raise ValueError("max_populations must be positive.")

        self._n_var = int(problem.n_var)
        self._n_obj = int(problem.n_obj)

        if self.initial_n_clusters is None:
            self.initial_n_clusters = self._n_obj + 1
        self.initial_n_clusters = int(self.initial_n_clusters)

        if self.initial_n_clusters < self._n_obj + 1:
            raise ValueError("initial_n_clusters must be at least problem.n_obj + 1.")
        if self.initial_n_clusters > self.smallest_population_size:
            raise ValueError("initial_n_clusters can not exceed smallest_population_size.")

        if self.archive_size_target is None:
            self.archive_size_target = max(4 * self.smallest_population_size, 256)
        self.archive_size_target = int(self.archive_size_target)

        self._validate_binary_problem(problem)
        self._n_eval_limit = self._extract_eval_limit()
        if self._n_eval_limit is not None and self._n_eval_limit < self.smallest_population_size:
            raise ValueError("The evaluation budget must be at least as large as smallest_population_size.")

        self._archive_x = np.empty((0, self._n_var), dtype=bool)
        self._archive_f = np.empty((0, self._n_obj), dtype=float)
        self._archive_s = []
        self._objective_discretization = np.zeros(self._n_obj, dtype=float)
        self._objective_discretization_in_effect = False
        self._archive_front_changed = False
        self._has_state_output = False
        self._eval_keys = ["F"]
        self._populations = []
        self._representative_population_index = None

    def _initialize_infill(self):
        X = self.random_state.integers(
            0,
            2,
            size=(self.smallest_population_size, self._n_var),
            dtype=np.int8,
        ).astype(bool)
        return Population.new("X", X)

    def _initialize_advance(self, infills=None, **kwargs):
        X, F, S = self._extract_population_arrays(infills, detect_state=True)
        self._seed_archive(X, F, S)

        state = _IMSPopulationState(
            X=X.copy(),
            F=F.copy(),
            S=self._copy_states(S),
            population_size=self.smallest_population_size,
            n_clusters=self.initial_n_clusters,
            generation_count=1,
            nis=0,
            active=True,
            rank0_f=self._rank0_objective_front(F) if self.stop_when_front_is_covered else None,
        )
        self._populations = [state]
        self._set_representative_population()

    def _infill(self):
        return None

    def _advance(self, infills=None, **kwargs):
        exhausted = False
        population_id = 0

        while population_id < self.max_populations:
            initialized_new = False
            if population_id >= len(self._populations):
                if not self._can_initialize_population(population_id):
                    break
                self._initialize_internal_population(population_id)
                initialized_new = True

            state = self._populations[population_id]
            if not initialized_new:
                if state.active:
                    exhausted = self._run_population_generation(state)
                    if self.stop_when_front_is_covered:
                        state.rank0_f = self._rank0_objective_front(state.F)
                        self._check_smaller_populations_need_to_stop(population_id)
            state.generation_count += 1

            population_id += 1

            if exhausted or not self._can_evaluate():
                break

            previous_generation_count = self._populations[population_id - 1].generation_count
            if previous_generation_count % self.generation_base != 0:
                break

        self._set_representative_population()
        return True

    def _finalize(self):
        return None

    def _set_optimum(self):
        self.opt = self._archive_population()

    def _validate_binary_problem(self, problem):
        if problem.xl is None or problem.xu is None:
            raise ValueError("MOGOMEAIMS requires explicit binary bounds xl=0 and xu=1.")

        xl = np.asarray(problem.xl, dtype=float)
        xu = np.asarray(problem.xu, dtype=float)

        if xl.shape != (self._n_var,) or xu.shape != (self._n_var,):
            raise ValueError("MOGOMEAIMS requires vector bounds for all binary variables.")

        if not np.allclose(xl, 0.0) or not np.allclose(xu, 1.0):
            raise ValueError("MOGOMEAIMS supports only binary decision variables with bounds [0, 1].")

        allowed_types = {None, bool, int, np.bool_, np.int8, np.int16, np.int32, np.int64}
        if problem.vtype not in allowed_types:
            raise ValueError("MOGOMEAIMS supports only binary decision variables.")

    def _extract_eval_limit(self) -> int | None:
        termination = self.termination
        if hasattr(termination, "n_max_evals"):
            value = termination.n_max_evals
            return None if value is None or math.isinf(value) else int(value)

        max_evals = getattr(termination, "max_evals", None)
        if max_evals is not None and hasattr(max_evals, "n_max_evals"):
            value = max_evals.n_max_evals
            return None if value is None or math.isinf(value) else int(value)

        return None

    def _extract_population_arrays(self, pop: Population, detect_state: bool) -> tuple[np.ndarray, np.ndarray, list[Any] | None]:
        X, F = pop.get("X", "F")
        X = np.asarray(X, dtype=bool)
        F = np.asarray(F, dtype=float)

        S = None
        state_values = pop.get("S", to_numpy=False)
        if detect_state:
            S = self._clean_state_values(state_values)
            self._has_state_output = S is not None
            self._eval_keys = ["F", "S"] if self._has_state_output else ["F"]
        elif self._has_state_output:
            S = self._copy_states(state_values)

        return X, F, S

    def _seed_archive(self, X: np.ndarray, F: np.ndarray, S: list[Any] | None):
        self._archive_x = np.empty((0, self._n_var), dtype=bool)
        self._archive_f = np.empty((0, self._n_obj), dtype=float)
        self._archive_s = [] if self._has_state_output else None
        self._archive_front_changed = False

        for i in range(len(X)):
            self._update_archive_without_replacement(
                X[i],
                F[i],
                None if S is None else S[i],
            )

    def _population_size_for(self, population_id: int) -> int:
        return int(self.smallest_population_size * (2 ** population_id))

    def _cluster_count_for(self, population_id: int) -> int:
        return int(self.initial_n_clusters + population_id)

    def _remaining_evaluations(self) -> float:
        if self._n_eval_limit is None:
            return float("inf")
        return float(self._n_eval_limit - self.evaluator.n_eval)

    def _can_initialize_population(self, population_id: int) -> bool:
        if population_id >= self.max_populations:
            return False

        pop_size = self._population_size_for(population_id)
        n_clusters = self._cluster_count_for(population_id)
        if n_clusters > pop_size:
            raise ValueError("n_clusters can not exceed the population size in IMS.")

        return self._remaining_evaluations() >= pop_size

    def _initialize_internal_population(self, population_id: int):
        pop_size = self._population_size_for(population_id)
        n_clusters = self._cluster_count_for(population_id)

        X = self.random_state.integers(
            0,
            2,
            size=(pop_size, self._n_var),
            dtype=np.int8,
        ).astype(bool)
        F, S = self._evaluate_population(X)

        for i in range(pop_size):
            self._update_archive_without_replacement(
                X[i],
                F[i],
                None if S is None else S[i],
            )

        state = _IMSPopulationState(
            X=X,
            F=F,
            S=S,
            population_size=pop_size,
            n_clusters=n_clusters,
            generation_count=0,
            nis=0,
            active=True,
            rank0_f=self._rank0_objective_front(F) if self.stop_when_front_is_covered else None,
        )
        self._populations.append(state)

        if self.stop_when_front_is_covered:
            self._check_smaller_populations_need_to_stop(population_id)

    def _run_population_generation(self, state: _IMSPopulationState) -> bool:
        objective_ranges = self._objective_ranges(state.F)
        cluster_members, cluster_means = self._cluster_population(state.F, objective_ranges, state.n_clusters)
        linkage_trees = [self._learn_linkage_tree(state.X[members]) for members in cluster_members]
        member_to_clusters = self._build_member_to_clusters(cluster_members, len(state.X))
        extreme_by_cluster = self._determine_extreme_clusters(cluster_means, state.n_clusters)

        new_X = state.X.copy()
        new_F = state.F.copy()
        new_S = self._copy_states(state.S) if self._has_state_output else None
        self._archive_front_changed = False
        exhausted = False

        for i in range(len(state.X)):
            cluster_index = self._select_operating_cluster(
                i,
                member_to_clusters,
                state.F[i],
                cluster_means,
                objective_ranges,
            )

            if extreme_by_cluster[cluster_index] == -1:
                child_x, child_f, child_s, exhausted = self._mix_parent_multiobjective(
                    parent_x=state.X[i],
                    parent_f=state.F[i],
                    parent_s=None if state.S is None else state.S[i],
                    cluster_members=cluster_members[cluster_index],
                    linkage_tree=linkage_trees[cluster_index],
                    population_x=state.X,
                    population_size=state.population_size,
                    nis=state.nis,
                )
            else:
                child_x, child_f, child_s, exhausted = self._mix_parent_singleobjective(
                    objective_index=int(extreme_by_cluster[cluster_index]),
                    parent_x=state.X[i],
                    parent_f=state.F[i],
                    parent_s=None if state.S is None else state.S[i],
                    cluster_members=cluster_members[cluster_index],
                    linkage_tree=linkage_trees[cluster_index],
                    population_x=state.X,
                    population_size=state.population_size,
                    nis=state.nis,
                )

            new_X[i] = child_x
            new_F[i] = child_f
            if new_S is not None:
                new_S[i] = self._copy_state(child_s)

            if exhausted:
                break

        state.X = new_X
        state.F = new_F
        state.S = new_S

        if self._archive_front_changed:
            state.nis = 0
        else:
            state.nis += 1

        self._adapt_objective_discretization()
        return exhausted

    def _set_representative_population(self):
        if not self._populations:
            self._representative_population_index = None
            self.pop = Population.empty()
            self.off = self.pop
            return

        representative_index = None
        for i in range(len(self._populations) - 1, -1, -1):
            if self._populations[i].active:
                representative_index = i
                break

        if representative_index is None:
            representative_index = len(self._populations) - 1

        self._representative_population_index = representative_index
        state = self._populations[representative_index]
        self.pop = self._population_from_arrays(state.X, state.F, state.S)
        self.off = self.pop

    def _objective_ranges(self, F: np.ndarray) -> np.ndarray:
        lower = np.min(F, axis=0)
        upper = np.max(F, axis=0)
        ranges = upper - lower
        return np.where(ranges > 0.0, ranges, 1.0)

    def _cluster_population(
        self,
        F: np.ndarray,
        objective_ranges: np.ndarray,
        n_clusters: int,
    ) -> tuple[list[np.ndarray], np.ndarray]:
        pool_size = len(F)
        if n_clusters == 1:
            mean = np.mean(F / objective_ranges, axis=0, keepdims=True)
            return [np.arange(pool_size, dtype=int)], mean

        cluster_size = min(pool_size, max(1, (2 * pool_size) // n_clusters))
        scaled = F / objective_ranges
        leaders = self._greedy_scattered_subset_selection(scaled, n_clusters)
        means = scaled[leaders].copy()

        for _ in range(100):
            distances = np.linalg.norm(scaled[:, None, :] - means[None, :, :], axis=2)
            labels = np.argmin(distances, axis=1)

            new_means = means.copy()
            for cluster_index in range(n_clusters):
                members = np.where(labels == cluster_index)[0]
                if len(members) > 0:
                    new_means[cluster_index] = np.mean(scaled[members], axis=0)

            epsilon = float(np.sum(np.linalg.norm(new_means - means, axis=1)))
            means = new_means
            if epsilon <= 1e-10:
                break

        clusters: list[np.ndarray] = []
        for cluster_index in range(n_clusters):
            distances = np.linalg.norm(scaled - means[cluster_index], axis=1)
            assigned = np.where(labels == cluster_index)[0]
            distances = distances.copy()
            distances[assigned] = 0.0
            members = np.argsort(distances, kind="mergesort")[:cluster_size].astype(int)
            clusters.append(members)
            means[cluster_index] = np.mean(scaled[members], axis=0)

        return clusters, means

    def _greedy_scattered_subset_selection(self, points: np.ndarray, number_to_select: int) -> np.ndarray:
        n_points, n_dim = points.shape
        if number_to_select > n_points:
            raise ValueError("n_clusters can not exceed the population size.")

        selected = np.empty(number_to_select, dtype=int)
        remaining = np.arange(n_points, dtype=int)

        random_dimension = int(self.random_state.integers(n_dim))
        first_local = int(np.argmax(points[remaining, random_dimension]))
        selected[0] = remaining[first_local]
        remaining[first_local] = remaining[-1]
        remaining = remaining[:-1]

        if number_to_select == 1:
            return selected

        nn_distances = np.linalg.norm(points[remaining] - points[selected[0]], axis=1)

        for n_selected in range(1, number_to_select):
            farthest_local = int(np.argmax(nn_distances))
            selected[n_selected] = remaining[farthest_local]
            remaining[farthest_local] = remaining[-1]
            remaining = remaining[:-1]

            if len(remaining) == 0:
                break

            nn_distances[farthest_local] = nn_distances[-1]
            nn_distances = nn_distances[:-1]

            current_distances = np.linalg.norm(points[remaining] - points[selected[n_selected]], axis=1)
            nn_distances = np.minimum(nn_distances, current_distances)

        return selected

    def _build_member_to_clusters(self, cluster_members: list[np.ndarray], population_size: int) -> list[list[int]]:
        result = [[] for _ in range(population_size)]
        for cluster_index, members in enumerate(cluster_members):
            for member in members:
                result[int(member)].append(cluster_index)
        return result

    def _determine_extreme_clusters(self, cluster_means: np.ndarray, n_clusters: int) -> np.ndarray:
        which_extreme = np.full(n_clusters, -1, dtype=int)
        objective_order = self.random_state.permutation(self._n_obj)

        if n_clusters == 1:
            return which_extreme

        for objective_index in objective_order:
            available = np.where(which_extreme == -1)[0]
            best_local = available[np.argmin(cluster_means[available, objective_index])]
            which_extreme[best_local] = int(objective_index)

        return which_extreme

    def _select_operating_cluster(
        self,
        solution_index: int,
        member_to_clusters: list[list[int]],
        solution_f: np.ndarray,
        cluster_means: np.ndarray,
        objective_ranges: np.ndarray,
    ) -> int:
        assigned_clusters = member_to_clusters[solution_index]
        if assigned_clusters:
            local = int(self.random_state.integers(len(assigned_clusters)))
            return int(assigned_clusters[local])

        scaled = solution_f / objective_ranges
        distances = np.linalg.norm(cluster_means - scaled[None, :], axis=1)
        return int(np.argmin(distances))

    def _learn_linkage_tree(self, cluster_x: np.ndarray) -> list[np.ndarray]:
        n_var = cluster_x.shape[1]
        order = self.random_state.permutation(n_var)
        subsets = [np.array([int(index)], dtype=int) for index in order]
        linkage_tree = [subset.copy() for subset in subsets]

        if n_var <= 1:
            return linkage_tree

        mi_matrix = self._mutual_information_matrix(cluster_x)
        similarity = mi_matrix[np.ix_(order, order)].copy()
        np.fill_diagonal(similarity, 0.0)
        subset_sizes = np.ones(n_var, dtype=int)
        nn_chain: list[int] = []

        while len(subsets) > 1:
            if not nn_chain:
                nn_chain.append(int(self.random_state.integers(len(subsets))))

            while len(nn_chain) < 3:
                nn_chain.append(self._nearest_neighbor(nn_chain[-1], similarity, subset_sizes))

            while nn_chain[-3] != nn_chain[-1]:
                previous = nn_chain[-2]
                current = nn_chain[-1]
                nxt = self._nearest_neighbor(current, similarity, subset_sizes)
                if similarity[current, nxt] == similarity[current, previous] and nxt != previous:
                    nxt = previous
                nn_chain.append(nxt)

            r0, r1 = sorted((nn_chain[-2], nn_chain[-1]))
            del nn_chain[-3:]

            # Match the C implementation's stale-chain guard. In exceptional
            # cases, the NN chain can contain an index that is no longer valid
            # after earlier merges within that chain.
            if r1 >= len(subsets):
                continue

            merged = np.concatenate([subsets[r0], subsets[r1]])
            linkage_tree.append(merged.copy())

            weight0 = subset_sizes[r0] / float(subset_sizes[r0] + subset_sizes[r1])
            weight1 = subset_sizes[r1] / float(subset_sizes[r0] + subset_sizes[r1])
            for i in range(len(subsets)):
                if i != r0 and i != r1:
                    similarity[i, r0] = weight0 * similarity[i, r0] + weight1 * similarity[i, r1]
                    similarity[r0, i] = similarity[i, r0]

            subsets[r0] = merged
            subset_sizes[r0] = subset_sizes[r0] + subset_sizes[r1]

            last_index = len(subsets) - 1
            if r1 != last_index:
                subsets[r1] = subsets[last_index]
                subset_sizes[r1] = subset_sizes[last_index]
                similarity[:, r1] = similarity[:, last_index]
                similarity[r1, :] = similarity[last_index, :]
                for i, value in enumerate(nn_chain):
                    if value == last_index:
                        nn_chain[i] = r1

            subsets.pop()
            subset_sizes = subset_sizes[:-1]
            similarity = similarity[:last_index, :last_index]
            np.fill_diagonal(similarity, 0.0)

        return linkage_tree

    def _mutual_information_matrix(self, cluster_x: np.ndarray) -> np.ndarray:
        X = np.asarray(cluster_x, dtype=float)
        m = float(len(X))

        p1 = np.mean(X, axis=0)
        entropy = self._entropy_binary(p1)
        p11 = (X.T @ X) / m
        p10 = p1[:, None] - p11
        p01 = p1[None, :] - p11
        p00 = 1.0 - p1[:, None] - p1[None, :] + p11

        joint_entropy = (
            self._entropy_term(p00)
            + self._entropy_term(p01)
            + self._entropy_term(p10)
            + self._entropy_term(p11)
        )
        mi = entropy[:, None] + entropy[None, :] - joint_entropy
        np.fill_diagonal(mi, entropy)
        return np.maximum(mi, 0.0)

    def _nearest_neighbor(self, index: int, similarity: np.ndarray, subset_sizes: np.ndarray) -> int:
        best = -1
        best_similarity = -np.inf
        best_size = np.inf

        for i in range(len(subset_sizes)):
            if i == index:
                continue

            value = similarity[index, i]
            size = subset_sizes[i]
            if value > best_similarity or (value == best_similarity and size < best_size):
                best = i
                best_similarity = value
                best_size = size

        return int(best)

    def _mix_parent_multiobjective(
        self,
        parent_x: np.ndarray,
        parent_f: np.ndarray,
        parent_s: Any,
        cluster_members: np.ndarray,
        linkage_tree: list[np.ndarray],
        population_x: np.ndarray,
        population_size: int,
        nis: int,
    ) -> tuple[np.ndarray, np.ndarray, Any, bool]:
        backup_x = parent_x.copy()
        backup_f = parent_f.copy()
        backup_s = self._copy_state(parent_s)
        candidate_x = backup_x.copy()
        changed = False
        exhausted = False

        number_of_sets = max(0, len(linkage_tree) - 1)
        order = self.random_state.permutation(number_of_sets)

        for linkage_group_index in order:
            subset = linkage_tree[int(linkage_group_index)]
            donor_index = int(cluster_members[int(self.random_state.integers(len(cluster_members)))])
            donor_x = population_x[donor_index]

            if np.array_equal(backup_x[subset], donor_x[subset]):
                continue

            candidate_x[:] = backup_x
            candidate_x[subset] = donor_x[subset]

            evaluation = self._evaluate_candidate(candidate_x)
            if evaluation is None:
                exhausted = True
                break

            candidate_f, candidate_s = evaluation
            _, is_dominated = self._update_archive_with_replacement(candidate_x, candidate_f, candidate_s)

            accept = self._weakly_dominates(candidate_f, backup_f) or (not is_dominated)
            if accept:
                backup_x[:] = candidate_x
                backup_f = candidate_f
                backup_s = candidate_s
                changed = True

        threshold = 1 + int(math.floor(math.log10(population_size)))
        if not exhausted and ((not changed) or (nis > threshold)) and len(self._archive_x) > 0:
            changed = False
            order = self.random_state.permutation(number_of_sets)

            for linkage_group_index in order:
                subset = linkage_tree[int(linkage_group_index)]
                donor_index = int(self.random_state.integers(len(self._archive_x)))
                donor_x = self._archive_x[donor_index]

                if np.array_equal(backup_x[subset], donor_x[subset]):
                    continue

                candidate_x[:] = backup_x
                candidate_x[subset] = donor_x[subset]

                evaluation = self._evaluate_candidate(candidate_x)
                if evaluation is None:
                    exhausted = True
                    break

                candidate_f, candidate_s = evaluation
                is_new_point, _ = self._update_archive_with_replacement(candidate_x, candidate_f, candidate_s)

                if self._dominates(candidate_f, backup_f) or is_new_point:
                    backup_x[:] = candidate_x
                    backup_f = candidate_f
                    backup_s = candidate_s
                    changed = True
                    break

            if not exhausted and not changed and len(self._archive_x) > 0:
                donor_index = int(self.random_state.integers(len(self._archive_x)))
                backup_x = self._archive_x[donor_index].copy()
                backup_f = self._archive_f[donor_index].copy()
                backup_s = self._copy_archive_state(donor_index)

        return backup_x, backup_f, backup_s, exhausted

    def _mix_parent_singleobjective(
        self,
        objective_index: int,
        parent_x: np.ndarray,
        parent_f: np.ndarray,
        parent_s: Any,
        cluster_members: np.ndarray,
        linkage_tree: list[np.ndarray],
        population_x: np.ndarray,
        population_size: int,
        nis: int,
    ) -> tuple[np.ndarray, np.ndarray, Any, bool]:
        backup_x = parent_x.copy()
        backup_f = parent_f.copy()
        backup_s = self._copy_state(parent_s)
        candidate_x = backup_x.copy()
        changed = False
        exhausted = False

        number_of_sets = max(0, len(linkage_tree) - 1)
        order = self.random_state.permutation(number_of_sets)

        for linkage_group_index in order:
            subset = linkage_tree[int(linkage_group_index)]
            donor_index = int(cluster_members[int(self.random_state.integers(len(cluster_members)))])
            donor_x = population_x[donor_index]

            if np.array_equal(backup_x[subset], donor_x[subset]):
                continue

            candidate_x[:] = backup_x
            candidate_x[subset] = donor_x[subset]

            evaluation = self._evaluate_candidate(candidate_x)
            if evaluation is None:
                exhausted = True
                break

            candidate_f, candidate_s = evaluation
            self._update_archive_with_replacement(candidate_x, candidate_f, candidate_s)

            if candidate_f[objective_index] <= backup_f[objective_index]:
                backup_x[:] = candidate_x
                backup_f = candidate_f
                backup_s = candidate_s
                changed = True

        threshold = 1 + int(math.floor(math.log10(population_size)))
        if not exhausted and ((not changed) or (nis > threshold)) and len(self._archive_x) > 0:
            archive_best = int(np.argmin(self._archive_f[:, objective_index]))
            donor_x = self._archive_x[archive_best]
            order = self.random_state.permutation(number_of_sets)
            changed = False

            for linkage_group_index in order:
                subset = linkage_tree[int(linkage_group_index)]

                if np.array_equal(backup_x[subset], donor_x[subset]):
                    continue

                candidate_x[:] = backup_x
                candidate_x[subset] = donor_x[subset]

                evaluation = self._evaluate_candidate(candidate_x)
                if evaluation is None:
                    exhausted = True
                    break

                candidate_f, candidate_s = evaluation
                self._update_archive_with_replacement(candidate_x, candidate_f, candidate_s)

                if candidate_f[objective_index] < backup_f[objective_index]:
                    backup_x[:] = candidate_x
                    backup_f = candidate_f
                    backup_s = candidate_s
                    changed = True
                    break

            if not exhausted and not changed:
                backup_x = self._archive_x[archive_best].copy()
                backup_f = self._archive_f[archive_best].copy()
                backup_s = self._copy_archive_state(archive_best)

        return backup_x, backup_f, backup_s, exhausted

    def _evaluate_population(self, X: np.ndarray) -> tuple[np.ndarray, list[Any] | None]:
        out = self.problem.evaluate(
            X,
            return_values_of=self._eval_keys,
            return_as_dictionary=True,
        )
        self.evaluator.n_eval += len(X)

        F = np.asarray(out["F"], dtype=float).copy()
        S = None
        if self._has_state_output:
            S = [self._copy_state(value) for value in out["S"]]

        return F, S

    def _evaluate_candidate(self, x: np.ndarray) -> tuple[np.ndarray, Any] | None:
        if not self._can_evaluate():
            return None

        out = self.problem.evaluate(
            x[None, :],
            return_values_of=self._eval_keys,
            return_as_dictionary=True,
        )
        self.evaluator.n_eval += 1

        f = np.asarray(out["F"][0], dtype=float).copy()
        state = None
        if self._has_state_output:
            state = self._copy_state(out["S"][0])

        return f, state

    def _can_evaluate(self) -> bool:
        if self._n_eval_limit is None:
            return True
        return self.evaluator.n_eval < self._n_eval_limit

    def _dominates(self, a: np.ndarray, b: np.ndarray) -> bool:
        return bool(np.all(a <= b) and np.any(a < b))

    def _weakly_dominates(self, a: np.ndarray, b: np.ndarray) -> bool:
        return bool(np.all(a <= b))

    def _same_objective_box(self, a: np.ndarray, b: np.ndarray) -> bool:
        if not self._objective_discretization_in_effect:
            return bool(np.array_equal(a, b))

        for i in range(self._n_obj):
            width = float(self._objective_discretization[i])
            if width <= 0.0:
                if a[i] != b[i]:
                    return False
            else:
                if int(np.trunc(a[i] / width)) != int(np.trunc(b[i] / width)):
                    return False
        return True

    def _update_archive_without_replacement(self, x: np.ndarray, f: np.ndarray, s: Any):
        if len(self._archive_x) == 0:
            self._add_to_archive(x, f, s)
            return

        dominated = False
        for archive_f in self._archive_f:
            if self._dominates(archive_f, f):
                dominated = True
                break
            if (not self._dominates(f, archive_f)) and self._same_objective_box(archive_f, f):
                dominated = True
                break

        if dominated:
            return

        dominated_indices = [i for i, archive_f in enumerate(self._archive_f) if self._dominates(f, archive_f)]
        if dominated_indices:
            self._remove_from_archive(dominated_indices)

        self._add_to_archive(x, f, s)

    def _update_archive_with_replacement(self, x: np.ndarray, f: np.ndarray, s: Any) -> tuple[bool, bool]:
        is_new_nondominated_point = True
        is_dominated_by_archive = False
        existing_index = None

        if len(self._archive_x) == 0:
            self._add_to_archive(x, f, s)
            self._archive_front_changed = True
            return True, False

        for i, archive_f in enumerate(self._archive_f):
            if self._dominates(archive_f, f):
                is_dominated_by_archive = True
                is_new_nondominated_point = False
                break

            if (not self._dominates(f, archive_f)) and self._same_objective_box(archive_f, f):
                existing_index = i
                is_new_nondominated_point = False
                break

        if is_new_nondominated_point:
            dominated_indices = [i for i, archive_f in enumerate(self._archive_f) if self._dominates(f, archive_f)]
            if dominated_indices:
                self._remove_from_archive(dominated_indices)
            self._add_to_archive(x, f, s)
            self._archive_front_changed = True

        if existing_index is not None:
            old_distance = self._hamming_distance_to_nearest_neighbor(self._archive_x[existing_index], existing_index)
            new_distance = self._hamming_distance_to_nearest_neighbor(x, existing_index)
            if new_distance > old_distance:
                self._archive_x[existing_index] = x.copy()
                self._archive_f[existing_index] = f.copy()
                if self._archive_s is not None:
                    self._archive_s[existing_index] = self._copy_state(s)

        return is_new_nondominated_point, is_dominated_by_archive

    def _add_to_archive(self, x: np.ndarray, f: np.ndarray, s: Any):
        self._archive_x = np.vstack([self._archive_x, x[None, :]])
        self._archive_f = np.vstack([self._archive_f, f[None, :]])
        if self._archive_s is not None:
            self._archive_s.append(self._copy_state(s))

    def _remove_from_archive(self, indices: Iterable[int]):
        if len(self._archive_x) == 0:
            return

        mask = np.ones(len(self._archive_x), dtype=bool)
        mask[list(indices)] = False
        self._archive_x = self._archive_x[mask]
        self._archive_f = self._archive_f[mask]
        if self._archive_s is not None:
            self._archive_s = [state for keep, state in zip(mask.tolist(), self._archive_s) if keep]

    def _hamming_distance_to_nearest_neighbor(self, x: np.ndarray, replacement_index: int | None) -> int:
        nearest = -1
        for i, archive_x in enumerate(self._archive_x):
            if replacement_index is not None and i == replacement_index:
                continue
            distance = int(np.count_nonzero(archive_x != x))
            if nearest < 0 or distance < nearest:
                nearest = distance
        return nearest

    def _adapt_objective_discretization(self):
        if len(self._archive_x) == 0:
            return

        lower_bound = int(0.75 * self.archive_size_target)
        upper_bound = int(1.25 * self.archive_size_target)

        if self._objective_discretization_in_effect and len(self._archive_x) < lower_bound:
            self._objective_discretization_in_effect = False

        if len(self._archive_x) <= upper_bound:
            return

        self._objective_discretization_in_effect = True
        archive_x_copy = self._archive_x.copy()
        archive_f_copy = self._archive_f.copy()
        archive_s_copy = self._copy_states(self._archive_s) if self._archive_s is not None else None
        objective_ranges = np.max(archive_f_copy, axis=0) - np.min(archive_f_copy, axis=0)

        lower_nc = 1
        upper_nc = 2 ** 25
        for iteration in range(25):
            nc = (lower_nc + upper_nc) // 2
            self._objective_discretization = objective_ranges / float(nc)

            if iteration > 0:
                self._archive_x = archive_x_copy.copy()
                self._archive_f = archive_f_copy.copy()
                self._archive_s = self._copy_states(archive_s_copy) if archive_s_copy is not None else None

            current_x = self._archive_x.copy()
            current_f = self._archive_f.copy()
            current_s = self._copy_states(self._archive_s) if self._archive_s is not None else None

            self._archive_x = np.empty((0, self._n_var), dtype=bool)
            self._archive_f = np.empty((0, self._n_obj), dtype=float)
            self._archive_s = [] if archive_s_copy is not None else None

            for i in range(len(current_x)):
                self._update_archive_without_replacement(
                    current_x[i],
                    current_f[i],
                    None if current_s is None else current_s[i],
                )

            if len(self._archive_x) <= lower_bound:
                lower_nc = nc
            else:
                upper_nc = nc

    def _front_covers(self, larger_front: np.ndarray, smaller_front: np.ndarray) -> bool:
        if len(smaller_front) == 0:
            return True
        if len(larger_front) == 0:
            return False

        for point in smaller_front:
            covered = False
            for candidate in larger_front:
                if self._dominates(candidate, point) or self._same_objective_box(candidate, point):
                    covered = True
                    break
            if not covered:
                return False
        return True

    def _check_smaller_populations_need_to_stop(self, population_id: int):
        larger_front = self._populations[population_id].rank0_f
        if larger_front is None:
            return

        for i in range(population_id - 1, -1, -1):
            smaller = self._populations[i]
            if not smaller.active or smaller.rank0_f is None:
                continue
            if self._front_covers(larger_front, smaller.rank0_f):
                smaller.active = False

    def _rank0_objective_front(self, F: np.ndarray) -> np.ndarray:
        if len(F) == 0:
            return np.empty((0, self._n_obj), dtype=float)

        dominated = np.zeros(len(F), dtype=bool)
        for i in range(len(F)):
            if dominated[i]:
                continue
            for j in range(i + 1, len(F)):
                if dominated[j]:
                    continue
                if self._dominates(F[i], F[j]):
                    dominated[j] = True
                elif self._dominates(F[j], F[i]):
                    dominated[i] = True
                    break
        return F[~dominated].copy()

    def _archive_population(self) -> Population:
        if len(self._archive_x) == 0:
            return Population.empty()
        return self._population_from_arrays(self._archive_x, self._archive_f, self._archive_s)

    def _population_from_arrays(
        self,
        X: np.ndarray,
        F: np.ndarray,
        S: list[Any] | None,
    ) -> Population:
        pop = Population.new("X", np.asarray(X, dtype=bool), "F", np.asarray(F, dtype=float))
        for individual in pop:
            individual.evaluated.update({"F"})

        if S is not None:
            for individual, state in zip(pop, S):
                copied = self._copy_state(state)
                individual.data["S"] = copied
                setattr(individual, "S", copied)
                individual.evaluated.update({"S"})

        return pop

    def _clean_state_values(self, state_values: list[Any]) -> list[Any] | None:
        if state_values is None:
            return None

        if all(self._is_missing_state_value(value) for value in state_values):
            return None

        return [self._copy_state(value) for value in state_values]

    def _is_missing_state_value(self, value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, np.ndarray) and value.ndim == 0:
            value = value.item()
        if np.isscalar(value):
            try:
                return bool(np.isinf(value))
            except TypeError:
                return False
        return False

    def _copy_archive_state(self, index: int) -> Any:
        if self._archive_s is None:
            return None
        return self._copy_state(self._archive_s[index])

    def _copy_states(self, states: list[Any] | None) -> list[Any] | None:
        if states is None:
            return None
        return [self._copy_state(state) for state in states]

    def _copy_state(self, state: Any) -> Any:
        if state is None:
            return None
        if isinstance(state, np.ndarray):
            return state.copy()
        if isinstance(state, list):
            return list(state)
        if isinstance(state, tuple):
            return tuple(state)
        return state

    @staticmethod
    def _entropy_term(probabilities: np.ndarray) -> np.ndarray:
        result = np.zeros_like(probabilities, dtype=float)
        mask = probabilities > 0.0
        result[mask] = -probabilities[mask] * np.log2(probabilities[mask])
        return result

    @staticmethod
    def _entropy_binary(probabilities: np.ndarray) -> np.ndarray:
        return MOGOMEAIMS._entropy_term(probabilities) + MOGOMEAIMS._entropy_term(1.0 - probabilities)


def run_MOGOMEA_IMS(
    problem,
    budget: int = 500000,
    runs: int = 10,
    seed: int = 1,
    smallest_population_size: int = 8,
    generation_base: int = 2,
    initial_n_clusters: int | None = None,
    archive_size_target: int | None = None,
    stop_when_front_is_covered: bool = False,
    max_populations: int = 20,
):
    from pymoo.optimize import minimize

    from pymoo_wrapper import WrapperProblem

    effective_clusters = initial_n_clusters if initial_n_clusters is not None else problem.n_obj + 1
    exp_attrs = {
        "smallest_population_size": f"{smallest_population_size}",
        "generation_base": f"{generation_base}",
        "initial_n_clusters": f"{effective_clusters}",
        "stop_when_front_is_covered": f"{int(stop_when_front_is_covered)}",
    }

    wrapper_problem = WrapperProblem(
        problem,
        algorithm_name="MOGOMEA_IMS",
        algorithm_info=f"MOGOMEA_IMS_{smallest_population_size}_{generation_base}_{effective_clusters}",
        exp_attributes=exp_attrs,
        fid=problem.n_obj * 10 + problem.id,
        folder_name="MOGOMEA_IMS",
    )

    for run_index in range(runs):
        algorithm = MOGOMEAIMS(
            smallest_population_size=smallest_population_size,
            generation_base=generation_base,
            initial_n_clusters=initial_n_clusters,
            archive_size_target=archive_size_target,
            stop_when_front_is_covered=stop_when_front_is_covered,
            max_populations=max_populations,
            seed=seed + run_index,
            save_history=False,
        )

        res = minimize(
            wrapper_problem,
            algorithm,
            termination=("n_eval", budget),
            seed=seed + run_index,
        )

        if res.opt is not None:
            for i, fitness in enumerate(res.opt):
                output_string = f"solution {i + 1}: "
                for value in np.atleast_1d(fitness.F):
                    output_string += f"F: {value}"

                state = fitness.get("S")
                if state is not None and not (np.isscalar(state) and np.isinf(state)):
                    for value in _iter_state_values(state):
                        output_string += f" S: {value}"

                print(output_string)

        print("===run finished===")
        wrapper_problem.reset()
