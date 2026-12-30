# Moment Tree

**Hypothesis.** A wide MLP can approximate its dense output cheaply by evaluating groups of neurons statistically and expanding only those groups whose approximation errors matter for the current input. Unexpanded groups still contribute to the prediction and can receive gradients through their summaries.

A second hypothesis is that allowing groups to collapse can help learning. A group that detects one simple feature should be cheap to evaluate. If the task later rewards finer distinctions, the group should be able to specialize again.

## A tree over neurons

For a query $q$, the dense reference is

$$
y(q) = \sum_i v_i [k_i^\top q]_+, \qquad [z]_+ = \max(0,z).
$$

Each leaf represents one neuron. Each internal node represents all its descendants. Start with a coarse estimate at the root. To refine a node, replace its contribution with the sum of its children's contributions. Stop at an error tolerance or compute budget. Expanding every node recovers the dense MLP exactly.

The objective is to **reduce output error per unit of computation**. Finding the largest inner products is only one possible way to do that. Many modest activations can collectively matter.

## Cheap summaries

Store a count, mean and coordinatewise variance for the keys in each group. For child weights $w_c=n_c/n_G$, merge the statistics elementwise.

$$
\mu_G=\sum_c w_c\mu_c, \qquad
s_G^2=\sum_c w_c\left(s_c^2+(\mu_c-\mu_G)^2\right).
$$

These marginal moments are exact. For a fixed query, approximate the distribution of preactivations across the group by a Gaussian with

$$
m=q^\top\mu_G, \qquad
\sigma^2 \approx \sum_j q_j^2 s_{G,j}^2.
$$

The mean is exact. The variance drops cross-coordinate covariance. Expanding a node exposes differences between child means that the diagonal approximation missed. This avoids storing a full covariance matrix per node.

For a first controlled experiment, give nearby neurons a shared output vector $v_G$. For a group sharing that vector, use the rectified Gaussian mean

$$
\hat y_G=n_G v_G\left[m\Phi(m/\sigma)+\sigma\phi(m/\sigma)\right],
$$

where $\Phi$ and $\phi$ are the standard normal CDF and density. At zero spread use $[m]_+$. For groups with distinct output vectors, substituting their mean can miss correlations between activation and output direction. Measure that error separately. One option is to begin evaluation at the roots of several trees, each with its own shared output direction.

## What should trigger expansion?

Under the Gaussian model, the expected magnitude of the tail across the ReLU boundary is

$$
\epsilon=\sigma\phi(|m|/\sigma)-|m|\Phi(-|m|/\sigma).
$$

This is the exact correction to applying ReLU to the Gaussian mean. **Once the correction is included, it no longer measures the remaining error.** A group can straddle zero and still be modeled very accurately.

Compare three ways to prioritize a split.

- Weight the tail correction by group size and output vector norm.
- Look one level ahead and measure the norm of the difference between the parent estimate and the sum of child estimates. Charge the lookahead to the compute budget.
- During evaluation, use the dense reference to measure the actual reduction in squared output error from each candidate split. Use this as an oracle for comparing the cheaper rules.

A split can increase error if different groups' errors had canceled. Track the error of the whole output as well as individual groups.

## Reversible collapse

Represent child keys relative to their parent,

$$
k_i=\mu_G+a_G u_i,
$$

with centered internal coordinates $u_i$ normalized to unit mean squared norm. Learn the parent position, scale and internal geometry separately. A small scale lets a group act like one feature while preserving its internal geometry.

There are two risks. Gradients to internal coordinates shrink with scale, and a collapsed group may never be selected for refinement. Even the scale gradient can vanish at symmetry. Compare unrestricted collapse with a small scale floor and occasional exploratory expansion at a temporarily increased scale. Test whether a group trained on a simple distinction can later learn a finer one.

Differentiable summaries provide a gradient path to their constituents. They do not guarantee distinct or nonzero gradients for every neuron. Rebuilding summaries and distributing gradients to all leaves may also cost as much as dense evaluation. Measure both costs, including how much can be shared across a batch.

## First experiments

1. **Approximation.** On a fixed MLP, plot relative output error against visited nodes and wall time. Compare random, variance-based, tail-based and lookahead refinement against the oracle. Include correlated keys and opposing output directions.
2. **Learning.** Compare a dense MLP, a top-k sparse MLP and Moment Tree at equal parameter count, then at equal wall time. Record held-out loss, gradient coverage, group scales, expansion frequency and recovery after collapse.
3. **Depth.** Compare passing only the estimated mean between layers with propagating diagonal uncertainty as well. Check calibration against dense outputs. Variation among neurons and uncertainty about the summed output are different quantities.

The central test is whether adaptive refinement reaches a target held-out loss faster than dense evaluation after accounting for routing, summary maintenance, memory traffic and backpropagation. A reduction in the number of evaluated neurons alone would not establish that result.
# moment-tree

## HPC experiment branch

The active CPU and GPU launchers transfer a Git bundle of the current branch
to a new private release on Storrs. Commit the code you want to run first.
Untracked files, the local dependency checkout and the virtual environment
stay on the workstation. The fractional CPU launcher separately stages the
prepared WikiText byte slice. Both launchers reuse existing HPC data caches.

Slurmlord is pinned by commit in `requirements-hpc.txt`. Use Python 3.11+
and a GitHub SSH key with read access for a fresh pip installation.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-hpc.txt
.venv/bin/slurmlord --help
```

For offline builds, clone the dependency into `.deps/slurmlord` and make
sure setuptools 64+ and wheel are installed in the build environment.
The local clone only supplies the pinned Git object. Uncommitted edits
there do not change a deployment.

```bash
git clone git@github.com:pjc15111/slurmlord.git .deps/slurmlord
bash hpc_git.sh --check
```

Run `bash hpc_git.sh` from the workstation to transfer the committed branch
and install the dependency without submitting jobs. The release contains
`checkout/`, `revision`, `branch` and `lord-deps/`. From that release on
Storrs, use `source smol-env.sh` followed by `"$py" -m lord --help`.
The workstation builds the wheel and Storrs installs it offline.

The existing operator commands `bash deploy_fraction_cpu.sh` and
`bash deploy_night_gpu.sh --rank32` include that transfer and submit jobs.
Slurmlord main provides replay and driver parallelism. This revision leaves
CPU arrays and the GPU successor chain in charge of Slurm scheduling.
