"""Base anchor functions"""
from __future__ import print_function
import numpy as np
import operator
import sklearn
import collections


class _BudgetExhausted(Exception):
    """Raised when the total sample budget for Anchors is exhausted."""
    pass


def matrix_subset(matrix, n_samples):
    if matrix.shape[0] == 0:
        return matrix
    n_samples = min(matrix.shape[0], n_samples)
    return matrix[np.random.choice(matrix.shape[0], n_samples, replace=False)]


class AnchorBaseBeam(object):
    def __init__(self):
        pass

    @staticmethod
    def kl_bernoulli(p, q):
        p = min(0.9999999999999999, max(0.0000001, p))
        q = min(0.9999999999999999, max(0.0000001, q))
        return (p * np.log(float(p) / q) + (1 - p) *
                np.log(float(1 - p) / (1 - q)))

    @staticmethod
    def dup_bernoulli(p, level):
        lm = p
        um = min(min(1, p + np.sqrt(level / 2.)), 1)
        qm = (um + lm) / 2.
#         print 'lm', lm, 'qm', qm, kl_bernoulli(p, qm)
        if AnchorBaseBeam.kl_bernoulli(p, qm) > level:
            um = qm
        else:
            lm = qm
        return um

    @staticmethod
    def dlow_bernoulli(p, level):
        um = p
        lm = max(min(1, p - np.sqrt(level / 2.)), 0)
        qm = (um + lm) / 2.
#         print 'lm', lm, 'qm', qm, kl_bernoulli(p, qm)
        if AnchorBaseBeam.kl_bernoulli(p, qm) > level:
            lm = qm
        else:
            um = qm
        return lm

    @staticmethod
    def compute_beta(n_features, t, delta):
        alpha = 1.1
        k = 405.5
        temp = np.log(k * n_features * (t ** alpha) / delta)
        return temp + np.log(temp)

    @staticmethod
    def lucb(sample_fns, initial_stats, epsilon, delta, batch_size, top_n,
             verbose=False, verbose_every=1, n_batches_before_fail=10000):
        # initial_stats must have n_samples, positive
        n_features = len(sample_fns)
        n_samples = np.array(initial_stats['n_samples'])
        positives = np.array(initial_stats['positives'])
        ub = np.zeros(n_samples.shape)
        lb = np.zeros(n_samples.shape)
        for f in np.where(n_samples == 0)[0]:
            n_samples[f] += 1
            positives[f] += sample_fns[f](1)
        if n_features == top_n:
            return range(n_features)
        means = positives / n_samples
        t = 1

        def update_bounds(t):
            sorted_means = np.argsort(means)
            beta = AnchorBaseBeam.compute_beta(n_features, t, delta)
            J = sorted_means[-top_n:]
            not_J = sorted_means[:-top_n]
            for f in not_J:
                ub[f] = AnchorBaseBeam.dup_bernoulli(means[f], beta /
                                                     n_samples[f])
            for f in J:
                lb[f] = AnchorBaseBeam.dlow_bernoulli(means[f],
                                                      beta / n_samples[f])
            ut = not_J[np.argmax(ub[not_J])]
            lt = J[np.argmin(lb[J])]
            return ut, lt
        ut, lt = update_bounds(t)
        B = ub[ut] - lb[lt]
        verbose_count = 0
        while B > epsilon:
            verbose_count += 1
            if verbose and verbose_count % verbose_every == 0:
                print('Best: %d (mean:%.10f, n: %d, lb:%.4f)' %
                      (lt, means[lt], n_samples[lt], lb[lt]), end=' ')
                print('Worst: %d (mean:%.4f, n: %d, ub:%.4f)' %
                      (ut, means[ut], n_samples[ut], ub[ut]), end=' ')
                print('B = %.2f' % B)
            n_samples[ut] += batch_size
            positives[ut] += sample_fns[ut](batch_size)
            means[ut] = positives[ut] / n_samples[ut]
            n_samples[lt] += batch_size
            positives[lt] += sample_fns[lt](batch_size)
            means[lt] = positives[lt] / n_samples[lt]
            t += 1
            ut, lt = update_bounds(t)
            B = ub[ut] - lb[lt]
            
            if verbose_count >= n_batches_before_fail:
                print(f"ERROR: STOPPING EARLY - Anchors failed to find a rule after {verbose_count}/{n_batches_before_fail} batches of size {batch_size} tried")
                break
        sorted_means = np.argsort(means)
        return sorted_means[-top_n:]

    @staticmethod
    def make_tuples(previous_best, state):
        # alters state, computes support for new tuples
        coverage_data = state['coverage_data']
        current_idx = state['current_idx']
        data = state['data'][:current_idx]
        labels = state['labels'][:current_idx]
        n_cov = coverage_data.shape[0]
        if len(previous_best) == 0:
            # Only consider features that appear in data or coverage
            active = np.where(data.any(axis=0) | coverage_data.any(axis=0))[0]
            tuples = [(int(f),) for f in active]
            for x in tuples:
                f = x[0]
                pres = data[:, f].nonzero()[0]
                state['t_idx'][x] = set(pres.tolist())
                state['t_nsamples'][x] = float(len(pres))
                state['t_positives'][x] = float(labels[pres].sum())
                state['t_order'][x].append(f)
                # Boolean mask: intersection via & instead of intersect1d
                state['t_coverage_idx'][x] = coverage_data[:, f] != 0
                state['t_coverage'][x] = float(state['t_coverage_idx'][x].sum()) / n_cov
            return tuples
        # Skip features with zero single-feature coverage (intersection would be empty)
        active_features = np.array([f for f in range(state['n_features'])
                                    if state['t_coverage'][(f,)] > 0], dtype=np.intp)
        # Pre-stack single-feature coverage masks: [n_cov, n_active]
        single_cov = np.column_stack([state['t_coverage_idx'][(int(f),)]
                                      for f in active_features])
        new_tuples = set()
        for t in previous_best:
            t_set = set(t)
            # Features to expand with (exclude those already in this tuple)
            mask = np.array([f not in t_set for f in active_features.tolist()])
            expand_feats = active_features[mask]
            if len(expand_feats) == 0:
                continue
            expand_cov = single_cov[:, mask]  # [n_cov, n_expand]

            t_idx_arr = np.fromiter(state['t_idx'][t], dtype=np.intp,
                                    count=len(state['t_idx'][t]))
            t_labels = state['labels'][t_idx_arr]
            t_data = state['data'][t_idx_arr]  # [n_parent, n_features]

            # Vectorized coverage: parent_cov[:, None] & per-feature cov
            parent_cov = state['t_coverage_idx'][t]
            combined_cov = parent_cov[:, None] & expand_cov  # [n_cov, n_expand]
            cov_counts = combined_cov.sum(axis=0)  # [n_expand]

            # Vectorized data stats across all expand features at once
            td_cols = t_data[:, expand_feats]  # [n_parent, n_expand]
            td_bool = td_cols != 0  # [n_parent, n_expand]
            feat_nsamples = td_bool.sum(axis=0)  # [n_expand]
            feat_positives = td_bool.T @ t_labels  # [n_expand] (matrix-vector multiply)

            # Lightweight loop for dict assignments only
            t_order_base = state['t_order'][t]
            for i, f in enumerate(expand_feats.tolist()):
                new_t = tuple(sorted(t + (f,)))
                if new_t in new_tuples:
                    continue
                new_tuples.add(new_t)
                state['t_order'][new_t] = list(t_order_base)
                state['t_order'][new_t].append(f)
                state['t_coverage_idx'][new_t] = combined_cov[:, i]
                state['t_coverage'][new_t] = float(cov_counts[i]) / n_cov
                present = td_bool[:, i].nonzero()[0]
                new_idx = t_idx_arr[present]
                state['t_idx'][new_t] = set(new_idx.tolist())
                state['t_nsamples'][new_t] = float(feat_nsamples[i])
                state['t_positives'][new_t] = float(feat_positives[i])
        return list(new_tuples)

    @staticmethod
    def get_sample_fns(sample_fn, tuples, state):
        # each sample fn returns number of positives
        sample_fns = []
        def complete_sample_fn(t, n):
            raw_data, data, labels = sample_fn(list(t), n)
            current_idx = state['current_idx']
            idxs = range(current_idx, current_idx + n)

            state['t_idx'][t].update(idxs)
            state['t_nsamples'][t] += n
            state['t_positives'][t] += labels.sum()
            state['data'][idxs] = data
            state['labels'][idxs] = labels
            state['current_idx'] += n
            max_samples = state.get('max_samples')
            if max_samples and state['current_idx'] >= max_samples:
                raise _BudgetExhausted()
            if state['current_idx'] >= state['data'].shape[0] - max(1000, n):
                prealloc_size = state['prealloc_size']
                state['data'] = np.vstack(
                    (state['data'],
                     np.zeros((prealloc_size, data.shape[1]), np.int8)))
                state['labels'] = np.hstack(
                    (state['labels'],
                     np.zeros(prealloc_size, np.int8)))
            return labels.sum()
        for t in tuples:
            sample_fns.append(lambda n, t=t: complete_sample_fn(t, n))
        return sample_fns


    @staticmethod
    def get_initial_statistics(tuples, state):
        stats = {
            'n_samples': [],
            'positives': []
        }
        for t in tuples:
            stats['n_samples'].append(state['t_nsamples'][t])
            stats['positives'].append(state['t_positives'][t])
        return stats

    @staticmethod
    def get_anchor_from_tuple(t, state):
        anchor = {'feature': [], 'mean': [], 'precision': [],
                  'coverage': [], 'examples': [], 'all_precision': 0}
        anchor['num_preds'] = state['data'].shape[0]
        normalize_tuple = lambda x: tuple(sorted(set(x)))  # noqa
        current_t = tuple()
        for f in state['t_order'][t]:
            current_t = normalize_tuple(current_t + (f,))

            mean = (state['t_positives'][current_t] /
                    state['t_nsamples'][current_t])
            anchor['feature'].append(f)
            anchor['mean'].append(mean)
            anchor['precision'].append(mean)
            anchor['coverage'].append(state['t_coverage'][current_t])
            anchor['examples'].append({})
        return anchor

    @staticmethod
    def anchor_beam(sample_fn, delta=0.05, epsilon=0.1, batch_size=10,
                    min_shared_samples=0, desired_confidence=1, beam_size=1,
                    verbose=False, epsilon_stop=0.05, min_samples_start=0,
                    max_anchor_size=None, verbose_every=1,
                    stop_on_first=False, coverage_samples=10000,
                    n_batches_before_fail=10000,
                    max_samples=500000):
        anchor = {'feature': [], 'mean': [], 'precision': [],
                  'coverage': [], 'examples': [], 'all_precision': 0,
                  'budget_exhausted': False}
        _, coverage_data, _ = sample_fn([], coverage_samples, compute_labels=False)
        coverage_data = coverage_data.astype(np.int8)
        raw_data, data, labels = sample_fn([], max(1, min_samples_start))
        data = data.astype(np.int8)
        labels = labels.astype(np.int8)
        mean = labels.mean()
        beta = np.log(1. / delta)
        lb = AnchorBaseBeam.dlow_bernoulli(mean, beta / data.shape[0])
        while mean > desired_confidence and lb < desired_confidence - epsilon:
            _, ndata, nlabels = sample_fn([], batch_size)
            data = np.vstack((data, ndata.astype(np.int8)))
            labels = np.hstack((labels, nlabels.astype(np.int8)))
            mean = labels.mean()
            lb = AnchorBaseBeam.dlow_bernoulli(mean, beta / data.shape[0])
        if lb > desired_confidence:
            anchor['num_preds'] = data.shape[0]
            anchor['all_precision'] = mean
            return anchor
        prealloc_size = batch_size * 100
        current_idx = data.shape[0]
        data = np.vstack((data, np.zeros((prealloc_size, data.shape[1]),
                                         np.int8)))
        labels = np.hstack((labels, np.zeros(prealloc_size, np.int8)))
        n_features = data.shape[1]
        state = {'t_idx': collections.defaultdict(lambda: set()),
                 't_nsamples': collections.defaultdict(lambda: 0.),
                 't_positives': collections.defaultdict(lambda: 0.),
                 'data': data,
                 'prealloc_size': prealloc_size,
                 'labels': labels,
                 'current_idx': current_idx,
                 'n_features': n_features,
                 't_coverage_idx': collections.defaultdict(lambda: set()),
                 't_coverage': collections.defaultdict(lambda: 0.),
                 'coverage_data': coverage_data,
                 't_order': collections.defaultdict(lambda: list()),
                 'max_samples': max_samples,
                 }
        current_size = 1
        best_of_size = {0: []}
        best_coverage = -1
        best_tuple = ()
        budget_exhausted = False
        t = 1
        if max_anchor_size is None:
            max_anchor_size = n_features
        try:
            while current_size <= max_anchor_size:
                tuples = AnchorBaseBeam.make_tuples(
                    best_of_size[current_size - 1], state)
                tuples = [x for x in tuples
                          if state['t_coverage'][x] > best_coverage]
                if len(tuples) == 0:
                    break
                sample_fns = AnchorBaseBeam.get_sample_fns(sample_fn, tuples,
                                                           state)
                initial_stats = AnchorBaseBeam.get_initial_statistics(tuples,
                                                                      state)
                # print tuples, beam_size
                chosen_tuples = AnchorBaseBeam.lucb(
                    sample_fns, initial_stats, epsilon, delta, batch_size,
                    min(beam_size, len(tuples)),
                    verbose=verbose, verbose_every=verbose_every,
                    n_batches_before_fail=n_batches_before_fail)
                best_of_size[current_size] = [tuples[x] for x in chosen_tuples]
                if verbose:
                    print('Best of size ', current_size, ':')
                # print state['data'].shape[0]
                stop_this = False
                for i, t in zip(chosen_tuples, best_of_size[current_size]):
                    # I can choose at most (beam_size - 1) tuples at each step,
                    # and there are at most n_feature steps
                    beta = np.log(1. /
                                  (delta / (1 + (beam_size - 1) * n_features)))
                    # beta = np.log(1. / delta)
                    # if state['t_nsamples'][t] == 0:
                    #     mean = 1
                    # else:
                    mean = state['t_positives'][t] / state['t_nsamples'][t]
                    lb = AnchorBaseBeam.dlow_bernoulli(
                        mean, beta / state['t_nsamples'][t])
                    ub = AnchorBaseBeam.dup_bernoulli(
                        mean, beta / state['t_nsamples'][t])
                    coverage = state['t_coverage'][t]
                    if verbose:
                        print(i, mean, lb, ub)
                    refine_count = 0
                    max_refine = min(n_batches_before_fail, 200)
                    while ((mean >= desired_confidence and
                           lb < desired_confidence - epsilon_stop) or
                           (mean < desired_confidence and
                            ub >= desired_confidence + epsilon_stop)):
                        # print mean, lb, state['t_nsamples'][t]
                        sample_fns[i](batch_size)
                        mean = state['t_positives'][t] / state['t_nsamples'][t]
                        lb = AnchorBaseBeam.dlow_bernoulli(
                            mean, beta / state['t_nsamples'][t])
                        ub = AnchorBaseBeam.dup_bernoulli(
                            mean, beta / state['t_nsamples'][t])
                        refine_count += 1
                        if refine_count >= max_refine:
                            print(f"Anchors: stopping refinement for tuple {t} after {refine_count} batches (mean={mean:.4f}, lb={lb:.4f}, ub={ub:.4f})")
                            break
                    if verbose:
                        print('%s mean = %.2f lb = %.2f ub = %.2f coverage: %.2f n: %d' % (t, mean, lb, ub, coverage, state['t_nsamples'][t]))
                    if mean >= desired_confidence and lb > desired_confidence - epsilon_stop:
                        if verbose:
                            print('Found eligible anchor ', t, 'Coverage:',
                                  coverage, 'Is best?', coverage > best_coverage)
                        if coverage > best_coverage:
                            best_coverage = coverage
                            best_tuple = t
                            if best_coverage == 1 or stop_on_first:
                                stop_this = True
                if stop_this:
                    break
                current_size += 1
        except _BudgetExhausted:
            budget_exhausted = True
            print(f"Anchors: sample budget exhausted ({state['current_idx']}/{max_samples}) at size {current_size}")
        if best_tuple == ():
            # Could not find an anchor, will now choose the highest precision
            # amongst the top K from every round
            if verbose:
                print('Could not find an anchor, now doing best of each size')
            tuples = []
            for i in range(0, current_size):
                tuples.extend(best_of_size[i])
            if not tuples:
                return anchor
            if state['current_idx'] >= max_samples:
                # Budget exhausted — pick best from existing stats without more sampling
                best_idx = max(range(len(tuples)),
                               key=lambda j: state['t_positives'][tuples[j]] / max(state['t_nsamples'][tuples[j]], 1))
                best_tuple = tuples[best_idx]
            else:
                sample_fns = AnchorBaseBeam.get_sample_fns(sample_fn, tuples,
                                                           state)
                initial_stats = AnchorBaseBeam.get_initial_statistics(tuples,
                                                                      state)
                try:
                    chosen_tuples = AnchorBaseBeam.lucb(
                        sample_fns, initial_stats, epsilon, delta, batch_size,
                        1, verbose=verbose)
                    best_tuple = tuples[chosen_tuples[0]]
                except _BudgetExhausted:
                    budget_exhausted = True
                    print(f"Anchors: sample budget exhausted during fallback ({state['current_idx']}/{max_samples})")
                    best_idx = max(range(len(tuples)),
                                   key=lambda j: state['t_positives'][tuples[j]] / max(state['t_nsamples'][tuples[j]], 1))
                    best_tuple = tuples[best_idx]
        # return best_tuple, state
        result = AnchorBaseBeam.get_anchor_from_tuple(best_tuple, state)
        result['budget_exhausted'] = budget_exhausted
        return result
