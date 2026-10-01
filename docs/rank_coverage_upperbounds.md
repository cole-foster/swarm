# Distributed Rank-Coverage Upper Bound for $d_k^G$

Assume smaller distances are better. Let $w$ be the number of workers, $k$ the requested result count, and $d_r^i$ worker $i$'s $r$th-smallest local result distance. Local result IDs must be unique across workers, or duplicates must be removed before applying these counts.

## Uniform rank-coverage bound

Choose a number of contributing workers

$$
1 \leq m \leq \min(w,k),
$$

and define the required local rank

$$
r_m = \left\lceil \frac{k}{m} \right\rceil.
$$

Let

$$
U_m = \operatorname{select}_m
\left(d_{r_m}^1,\ldots,d_{r_m}^w\right),
$$

where $\operatorname{select}_m$ returns the $m$th-smallest value. Then

$$
d_k^G \leq U_m.
$$

At least $m$ workers have $d_{r_m}^i \leq U_m$. Each contributes at least $r_m$ candidates within $U_m$, and

$$
m r_m \geq k.
$$

Therefore at least $k$ collectively discovered candidates have distance at most $U_m$.

The tightest bound in this family is

$$
\widetilde d_k^G = \min_{1\leq m\leq\min(w,k)} U_m.
$$

This includes the endpoint cases:

$$
U_1 = \min_i d_k^i,
$$

and, when $k$ is divisible by $w$ and $w\leq k$,

$$
U_w = \max_i d_{k/w}^i.
$$

When $w>k$, only $k$ workers are useful for the rank-one bound:

$$
U_k = \operatorname{select}_k(d_1^1,\ldots,d_1^w),
$$

rather than taking the maximum first-best distance across all $w$ workers.

## Example

For $k=10$ and $w=12$, useful $(m,r_m)$ choices include

$$
(1,10),\ (2,5),\ (3,4),\ (4,3),\ (5,2),\ (10,1).
$$

For $(m,r_m)=(5,2)$, read every worker's second-best distance, select the five smallest values, and use the largest of those five values. Equivalently, take the fifth-smallest value among all published second-best distances.

## Pseudocode

```cpp
distance_t rank_coverage_bound(const Workers& workers,
                               size_t k,
                               Scratch& scratch) {
  const size_t w = workers.size();
  distance_t best_bound = infinity;

  for (size_t m = 1; m <= std::min(w, k); ++m) {
    const size_t r = (k + m - 1) / m;  // ceil(k / m)

    scratch.values.resize(w);
    for (size_t i = 0; i < w; ++i) {
      // Return infinity if worker i has fewer than r valid results.
      scratch.values[i] = workers[i].distance_at_rank(r);
    }

    std::nth_element(scratch.values.begin(),
                     scratch.values.begin() + (m - 1),
                     scratch.values.end());

    best_bound = std::min(best_bound, scratch.values[m - 1]);
  }

  return best_bound;
}
```

The published local values may be stale. Because local order statistics only decrease as closer results are found, stale values produce a looser but still valid upper bound.

## Fully generalized allocation

Allow worker-specific prefix lengths $p_i$ satisfying

$$
p_i \geq 0,
\qquad
\sum_{i=1}^{w} p_i \geq k.
$$

Every such allocation provides the bound

$$
U(\mathbf p) =
\max_{i:p_i>0} d_{p_i}^i,
\qquad
d_k^G \leq U(\mathbf p).
$$

Optimizing over the allocation gives the exact collective threshold:

$$
d_k^G =
\min_{\mathbf p:\,\sum_i p_i\geq k}
\max_{i:p_i>0} d_{p_i}^i.
$$

The rank-coverage bound is the cheap uniform-quota approximation. The pointer-balancing refinement implements the general unequal allocation and can tighten the bound opportunistically when a worker is idle.
