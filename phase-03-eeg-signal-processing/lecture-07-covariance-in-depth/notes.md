# L3.7: Covariance in Depth

**Phase 3: EEG Signal Processing** | Roadmap ID: `L3.7` | ~3 hours (1 hour reading, 2 hours hands-on)

**Topics:** symmetry, positive semi-definite (PSD) versus SPD, the singularity fix via Ledoit-Wolf shrinkage, Riemannian geometry intro

**Expected output:** nine solved checks in `exercises.py` that end with a working shrinkage covariance function, feeding the Phase 3 project

**Requires:** [L3.6 EEG feature extraction](../lecture-06-eeg-feature-extraction/notes.md). You need per-trial `(C, C)` covariance matrices and the class averages from that lecture.

**Next:** [Phase 3 project](../project-eeg-preprocessing-pipeline/README.md)

## What this lecture is

L3.6 computed covariance matrices and compared them. That only needed arithmetic.
This lecture asks the next question: can the matrix be inverted, and can its
logarithm be taken? The answer is not always yes, and the reason is structural, not
a bug.

The lecture is about one matrix type and three ideas. **Symmetry** is free and
gives you real eigenvalues. **Strict positive definiteness** is not free: an EEG
covariance can lose it the moment average referencing or ICA removes a spatial
direction, and every method in Phase 4 that inverts or logarithms the matrix then
crashes or returns `nan`. **Shrinkage** is the standard fix, and it comes with a
one-line call in both scikit-learn and PyRiemann. The last part is a first look at
Riemannian geometry, which is what the shrink-stabilised matrices are for.

The stated output of this lecture is the Phase 3 project, built in the
`project-eeg-preprocessing-pipeline` folder. This lecture supplies the last piece
that project needs: the exercises end with a working shrinkage covariance
function, exactly the function the pipeline's final step calls.

## Why we do it now

L3.6 produced class-averaged covariance matrices and a contrast. Phase 4's CSP
solves a generalised eigenvalue problem between them, and Riemannian classifiers
take a matrix logarithm. Both are one line of code and both fail on a matrix with
a zero eigenvalue.

The zero eigenvalue is not rare. L3.4 removed ICA components, average referencing
is common in the epoching step, and both operations deliberately delete a
direction from the data. The covariance of the result is singular by construction.
So the object that looked like the finish line of the last lecture is, on real
data, usually an object that breaks the next lecture. That is the whole reason
this lecture exists.

## What you can do after this lecture

- Show that a spatial covariance is symmetric, and read its eigenvalues with
  `np.linalg.eigvalsh`.
- Tell a positive semi-definite matrix from a positive definite one, and say
  which one CSP and the matrix logarithm need.
- Name the three common sources of singularity in a real EEG covariance.
- Reproduce the rank drop that common average referencing causes, in one line.
- Write the Ledoit-Wolf shrinkage formula and say what `alpha` does to the
  eigenvalues.
- Fit a shrinkage covariance in scikit-learn without the transpose bug, and in
  PyRiemann over a whole tensor.
- Explain why the arithmetic mean of two SPD matrices can have a larger
  determinant than either, and what the Riemannian mean does instead.

## Where it leads

Phase 4 is two answers to the same question. CSP (L4.2) takes the two class
covariances, solves `Cov_left w = lambda * Cov_right w`, and keeps the filters
with an extreme variance ratio; it needs `Cov_right` invertible. Riemannian
geometry (L4.4) never inverts between classes: it places each SPD matrix on the
manifold, takes a Riemannian mean per class, and classifies by distance, or
projects to the tangent space and runs logistic regression there. The Phase 3
project puts the shrinkage covariance at the end of the preprocessing pipeline so
that every matrix entering Phase 4 is strictly positive definite.

---

## Part 1: Symmetry and the eigenvalue view

For an EEG trial `X` of shape `(C, T)`, the spatial covariance matrix is

```text
Cov = (X @ X.T) / (T - 1)
```

with shape `(C, C)`. It is **symmetric** by construction:
`Cov[i, j] = Cov[j, i]`, because both sides are the same sum of products
`x_i[t] * x_j[t]`, only in the other order.

Symmetry is not cosmetic. It guarantees that every eigenvalue is a real number,
so the matrix has an honest spectrum with no complex pairs, and it lets you use
the symmetric solver:

```python
eigs = np.linalg.eigvalsh(cov)   # real, sorted ascending, faster than eigvals
```

Use `eigvalsh`, not `eigvals`. The general solver does not know the matrix is
symmetric, works harder, and can return tiny imaginary parts that make a
comparison like `eig > 0` fail for reasons that are hard to see.

The eigenvalues are the variances along the matrix's eigenvector directions: the
largest one is the direction with the most power, the smallest is the quietest
direction. For 22 channels that is 22 variances that describe the whole matrix,
and the eigenvector of the largest one is close to the spatial pattern a CSP
filter would look for.

## Part 2: PSD versus SPD

Two neighbouring definitions, with a large practical difference.

| Property | Positive semi-definite (PSD) | Positive definite (SPD) |
| :--- | :--- | :--- |
| Symmetry | Yes | Yes |
| Eigenvalues | All `>= 0` | All strictly `> 0` |
| Invertible | No, if one eigenvalue is zero | Yes |
| Matrix logarithm | Not always | Always, unique |
| Valid covariance | Yes | Yes, and better conditioned |
| Enough for CSP and Riemannian | No | Yes |

A sampled covariance is PSD in theory: a variance cannot be negative, so the
eigenvalues cannot be negative either. A **PSD** matrix with a zero eigenvalue is
a perfectly good covariance for a signal that has no power in one spatial
direction. It is also a matrix you cannot invert.

That is the problem. CSP needs `Cov_right` inverted (or a solve with it), and the
matrix logarithm needs every eigenvalue strictly positive. `log(0)` is minus
infinity, and `np.linalg.inv` on a singular matrix raises `LinAlgError`. Both
failures happen after the lecture that produced the matrix looked completely
successful, which is why they are worth a lecture of their own.

## Part 3: The singularity trap

In theory `np.cov(trial)` is at least PSD, and SPD when the trial has more samples
than channels and nothing has been projected away. On real EEG it frequently is
not. There are three common causes, and all three appear in this course.

**Common average referencing (CAR).** Subtracting the channel mean at every time
point,

```python
trial_car = trial - trial.mean(axis=0, keepdims=True)
```

forces the sum of all channels to zero at every sample. The channel rows of the
trial are therefore linearly dependent, the rank drops by exactly one, and the
covariance has one eigenvalue at zero. Not "small": zero, up to floating point,
which shows up as something like `1e-16`. The condition number
`max_eig / min_eig` then becomes huge: dividing a normal-scale eigenvalue by
`1e-16` gives a number near `1e16`, and the matrix is numerically unusable even
though it inverts without an exception.

**ICA artifact removal (L3.4).** Excluding `k` ICA components projects the data
onto the remaining `C - k` dimensions, so the rank drops by `k` and the covariance
has `k` zero eigenvalues. ICA is the right thing to do; the rank loss is the price.

**Short trial windows.** When `T` is small relative to `C`, the sample covariance
is a noisy estimate and is ill-conditioned even when it is technically
invertible. For `T < C` the rank cannot exceed `T`, so the matrix is singular by
counting alone. A 250 ms window at 250 Hz is 63 samples; an 8-channel covariance
from 63 samples is invertible, but its smallest eigenvalues are mostly noise.

The same trap can be stated as a checklist: if the matrix came out of a pipeline
that centred the channels, removed components, or used short windows, assume it is
singular and verify before inverting.

## Part 4: The fix: Ledoit-Wolf shrinkage

Ledoit-Wolf shrinkage pulls a noisy or singular sample covariance slightly toward
a well-conditioned diagonal matrix:

```text
Cov_shrunk = (1 - alpha) * Cov_sample + alpha * mu * I
```

where `mu` is the average variance, `trace(Cov_sample) / C`, and `alpha` is
between 0 and 1.

- `alpha = 0` gives the raw sample covariance, with all of its noise.
- `alpha = 1` gives `mu * I`, a diagonal matrix that ignores every correlation.
- The estimator picks `alpha` from the data itself: more shrinkage when trials
  are short or noisy, less when the data is clean.

The identity part is what fixes the singularity. Each eigenvalue of the shrunk
matrix is

```text
lambda_shrunk = (1 - alpha) * lambda_sample + alpha * mu
```

and `mu > 0` for any signal that is not identically zero, so every eigenvalue is
lifted strictly above zero. The result is **SPD by construction**, no matter how
singular the input was. That is the guarantee the rest of the phase depends on.

The cost is bias: shrinkage moves the matrix away from the sample estimate, so the
covariance you classify with is slightly wrong on purpose. The bias is small when
`alpha` is small, and `alpha` is small exactly when the data is good enough not to
need much help.

## Part 5: The same thing in Python

Two libraries, two conventions, one transpose trap.

**scikit-learn.** `LedoitWolf` expects `(n_samples, n_features)`, which for EEG is
`(n_times, n_channels)`. A trial is `(n_channels, n_times)`, so transpose it:

```python
from sklearn.covariance import LedoitWolf

# trial has shape (n_channels, n_times)
cov_lw = LedoitWolf().fit(trial.T).covariance_   # shape (n_channels, n_channels)
shrinkage = LedoitWolf().fit(trial.T).shrinkage_  # alpha, a scalar in [0, 1]
```

Forget the transpose and `LedoitWolf` treats the six channels as six samples and
the 750 time points as 750 features: you get a `(n_times, n_times)` matrix, no
error, and numbers that are meaningless.

**PyRiemann.** `Covariances` accepts the whole tensor and loops over trials itself:

```python
from pyriemann.estimation import Covariances

covs = Covariances(estimator="lwf").transform(X)  # (n_trials, C, C)
```

`X` must be `(n_trials, n_channels, n_times)`, time last. `"lwf"` is Ledoit-Wolf;
`"scm"` is the plain sample covariance, which is what you use when you want to see
how unstable the raw estimate is.

Both calls give you the same thing, and both are strict SPD. The batch version is
what the Phase 3 project uses, because the pipeline already has a 3D tensor.

## Part 6: Reading the numbers

Three diagnostics are enough for everything in this phase.

```python
print("symmetric:", np.allclose(cov, cov.T))
print("min eigenvalue:", float(np.min(np.linalg.eigvalsh(cov))))
print("condition number:", float(np.linalg.cond(cov)))
```

`np.allclose` on the transpose is the symmetry check. `eigvalsh(...)[0]` is the
smallest eigenvalue: it should be positive, and it is the number that says whether
the matrix is SPD. `np.linalg.cond` is the ratio of the largest to the smallest
singular value, which for a symmetric PSD matrix is the same as the eigenvalue
ratio. A condition number of a few tens is healthy; `inf`, or `1e16`, means a
direction with no variance.

The exercise file wraps these three into one function:

```python
def is_spd(mat, tol=1e-10):
    ...
```

The tolerance exists because "zero" is never exactly zero in floating point. A
CAR covariance's smallest eigenvalue is about `1e-16` times the scale of the data,
which is zero for every practical purpose, so the test is `eigenvalue > tol`, not
`eigenvalue > 0`.

## Part 7: Riemannian geometry intro

Once every matrix is strictly positive definite, it is a point on a particular
curved space: the **SPD manifold**. The mathematics of that space is different from
the flat Euclidean space you have been averaging in, and the difference is not
decoration.

**The swelling effect.** Averaging two SPD matrices entry by entry can produce a
matrix with a larger determinant than either input. Take

```text
C1 = [[4, 0], [0, 1]]      det = 4
C2 = [[1, 0], [0, 4]]      det = 4
Euclidean mean = [[2.5, 0], [0, 2.5]]      det = 6.25
```

The mean has more volume than either matrix it came from, and every distance
measured from that mean is distorted. That is the motivation for a mean and a
distance that live on the manifold itself rather than in the ambient Euclidean
space.

**The Riemannian fix.** The SPD manifold has a distance and a shortest path
between matrices, a geodesic, defined through the matrix logarithm. The
**Riemannian mean** is the point that minimises the sum of squared geodesic
distances; it does not swell, because it is computed in the space the matrices
actually live in. The distance between two matrices is

```text
d(C1, C2) = || log(C1^(-1/2) @ C2 @ C1^(-1/2)) ||_F
```

which is affine-invariant: scale the data by any invertible matrix and the
distance does not change.

That gives three tools, all in Phase 4:

1. **Riemannian mean** per class, the centroid a classifier compares against.
2. **MDM**, minimum distance to Riemannian mean: compute the distance from a trial
   to each class mean and take the nearer one. No CSP, no filtering.
3. **Tangent space projection:** map every matrix through the matrix logarithm to
   the tangent space at the mean, flatten it to a vector, and run
   `LogisticRegression` or `SVM` there (L4.4). It is a standard strong baseline
   for motor imagery and it is one of the reasons shrinkage matters: the log is
   only defined on the SPD cone.

## Part 8: Mistakes to expect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `LinAlgError: Singular matrix` | inverting a raw covariance after CAR | shrink first, then invert |
| `nan` from `np.log(cov)` | zero or negative eigenvalue | check `is_spd`, then shrink |
| The Ledoit-Wolf covariance is `(250, 250)` | fitted on `trial`, not `trial.T` | fit on the transpose |
| PyRiemann raises about the input shape | passed `(n_trials, n_times, n_channels)` | `X.transpose(0, 2, 1)` |
| `shrinkage_` is `1.0` | fewer samples than features, or a flat channel | more samples, drop the bad channel |
| `is_spd` is False for a matrix that inverts | `tol` is larger than the smallest eigenvalue | scale the data, or relax `tol` |
| Condition number is `inf` | an exact zero eigenvalue (CAR) | expected, that is the singularity |
| CAR works but CSP still fails | rank deficiency is still there | shrink after CAR, not instead of it |
| The SPD test passes but training is unstable | the check only tested symmetry | test the eigenvalues with `eigvalsh` |

The fourth row is the one to internalise. scikit-learn and PyRiemann disagree
about which axis is samples: sklearn wants rows to be samples of a `(samples,
features)` matrix, PyRiemann wants a `(trials, channels, times)` tensor. Both are
internally consistent, and mixing them gives a shape error or, worse, a
transposed matrix that produces plausible-looking numbers.

## Part 9: Checkpoint

```text
[ ] You can show a covariance is symmetric from its definition
[ ] You can tell PSD from SPD and say which one CSP needs
[ ] You can name the three sources of singularity in real EEG
[ ] You can reproduce the CAR rank drop in one line
[ ] You can write the shrinkage formula and say what alpha does
[ ] You can fit LedoitWolf on a (C, T) trial without the transpose bug
[ ] You can explain why the Euclidean mean of two SPD matrices can swell
[ ] exercises.py prints 9/9 PASS
```

## Part 10: Exercises

The folder contains `exercises.py` with four exercises and nine checks:

```bash
python exercises.py
```

1. **SPD validator.** Write `is_spd(mat, tol=1e-10)`: a square matrix, symmetric
   within `np.allclose(mat, mat.T, atol=1e-8)`, with every eigenvalue strictly
   above `tol`. The checks verify the identity matrix passes, a non-symmetric
   matrix fails, and a singular matrix fails.
2. **Reproduce the CAR singularity.** Write `apply_car(trial)` subtracting the
   channel mean at each time point. The checks verify the shape is unchanged and
   that the sample covariance of the CAR trial fails `is_spd`, with a smallest
   eigenvalue at or below `1e-10`.
3. **Fix it with Ledoit-Wolf.** Write `shrinkage_cov_single(trial)` fitting
   `LedoitWolf` on `trial.T` and returning `.covariance_`. The checks verify the
   `(C, C)` shape and that every eigenvalue is strictly above `0.1`.
4. **Batch shrinkage covariances.** Write `shrinkage_cov_batch(X)` with one
   `Covariances(estimator="lwf").transform(X)` call. The checks verify the
   `(n_trials, C, C)` shape and that all twelve matrices are SPD.

This last function is the one the Phase 3 project imports. The exercises are
ordered so that you build the validator, prove the failure exists, fix it for one
trial, and then scale the fix to a whole tensor.

Two more with no automatic check:

- Build CAR trials with 250, 100 and 50 time samples per trial and print
  `LedoitWolf().fit(trial.T).shrinkage_` for each. Plot or tabulate the three and
  explain the ordering from the estimator's own logic.
- Fit Ledoit-Wolf on a raw trial and on the same trial after CAR, and compare the
  two `shrinkage_` values. Explain why the singular one is sealed with more
  shrinkage.

## Part 11: What comes next

The Phase 3 project assembles the whole phase into one reusable module: a raw
recording goes through a 4 to 40 Hz band-pass, a 50 Hz notch, train-only ICA,
epoching, and the shrinkage covariance estimate from this lecture. That module is
the entry point for Phase 4, where the covariance matrices stop being objects to
inspect and become the features of a classifier.

From here the two roads are CSP and Riemannian geometry, and both assume every
matrix has strictly positive eigenvalues. If you take one habit out of this
lecture, make it this one: after average referencing, after ICA, and after cutting
short windows, shrink the covariance before you use it.
