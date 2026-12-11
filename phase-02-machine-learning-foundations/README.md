# Phase 2 - Machine Learning Foundations

*8 lectures, ~22 hours. The phase that decides whether your results are real.*

This phase teaches classical machine learning through the failure mode that ruins
most beginner results: leakage. Every lecture either adds a model, adds an
evaluation tool, or closes a hole through which test data can reach training. By
the end you can compare four model families honestly and say which one you would
deploy.

New here? Read [What is a BCI](../docs/what-is-bci.md) first, then
[Phase 0](../phase-00-python-foundations/README.md) if Python is new to you.

## Before you start

- Python 3.12 or newer, with the dependencies from
  [`requirements.txt`](../requirements.txt) installed in a virtual environment.
- Comfort with NumPy arrays: shapes, indexing, `np.mean`. Phase 1 covers this.
- About 10 to 15 hours for the readings plus the exercises, and 4 to 6 hours for
  the project.

```bash
python -m pip install -r requirements.txt
```

## Lectures

| ID | Lecture | Topics | Output | Status |
| :--- | :--- | :--- | :--- | :--- |
| L2.1 | [What machine learning is](lecture-01-what-ml-is/notes.md) | Supervised, unsupervised and self-supervised learning, loss, optimisation, parameters versus hyperparameters, overfitting | `ml_pipeline.py` and 9 checks | Published |
| L2.2 | [The scikit-learn pattern](lecture-02-scikit-learn-pattern/notes.md) | `fit`, `transform`, `predict`, estimators versus transformers, `train_test_split`, the fit-on-train-only rule | `three_model_table.py` and 7 checks | Published |
| L2.3 | [Linear and logistic regression](lecture-03-linear-and-logistic-regression/notes.md) | Weights and bias, sigmoid, decision boundaries, L1 and L2 regularisation, the `C` parameter | `boundary_plots.py` and 7 checks | Published |
| L2.4 | [Trees, ensembles and SVM](lecture-04-trees-ensembles-svm/notes.md) | Decision trees, `max_depth`, random forests, gradient boosting, margins, RBF kernel, `gamma` | `overfitting_curve.py` and 7 checks | Published |
| L2.5 | [Evaluation](lecture-05-evaluation/notes.md) | Train, validation and test roles, balanced accuracy, ROC-AUC, Cohen's kappa, `LeaveOneGroupOut` | `metrics_table.py` and 9 checks | Published |
| L2.6 | [Pipelines and tuning](lecture-06-pipelines-and-tuning/notes.md) | `make_pipeline`, `ColumnTransformer`, `GridSearchCV`, `RandomizedSearchCV`, nested cross-validation | `tuned_pipeline.py` and 8 checks | Published |
| L2.7 | [Data leakage](lecture-07-data-leakage/notes.md) | Preprocessing leakage, feature selection leakage, group leakage, temporal leakage, a five point audit | `leakage_demo.py` and 6 checks | Published |
| L2.8 | [Dimensionality reduction](lecture-08-dimensionality-reduction/notes.md) | PCA, explained variance, LDA, t-SNE and UMAP, keeping projections inside the pipeline | `pca_and_lda.py` and 8 checks | Published |

Every folder has notes, at least one runnable file, and an `exercises.py` with a
PASS or FAIL checker that keeps going after a failure.

## How each lecture is organised

1. What the lecture is, why it comes at this point, what you can do afterwards, and
   where it leads. Read this first, it is four short paragraphs.
2. Parts with explanations and small code examples.
3. A lecture output: one script that you build, run, and compare against the
   printed output in the notes.
4. Mistakes to expect, a checkpoint list, and the exercises.

The outputs use two fixed datasets, `load_breast_cancer` and `load_wine`, so you
never wait for a download. Both come with scikit-learn.

## Order of work

Do them in order. Lectures 2.3 and 2.4 use the split and scaling from 2.2, and
2.6 and 2.7 use the metrics from 2.5. If you skip ahead, the later lecture will
look like arbitrary rules.

| If you have | Do this |
| :--- | :--- |
| 1 hour | L2.1, no code needed |
| 3 hours | L2.1 and L2.2, including exercises |
| A weekend | L2.1 to L2.5 |
| A week | Everything plus the project |

## Project: Classification Bake-Off

Four model families plus a dummy baseline, each inside a leak-free pipeline, each
tuned with an inner cross-validation and scored with an outer one. You also
reproduce a leakage failure and fix it, then write a two page report.

```bash
cd project-classification-bake-off
python bake_off.py
python leakage_demo.py
python check_project.py
```

Start with the [project README](project-classification-bake-off/README.md). The
checker grades sixteen criteria, including the leakage demo and the report.

## What you can do when this phase is done

- Load a dataset, split it, and scale it without leaking test statistics.
- Choose between a linear model, a forest, boosting, and an SVM with a reason.
- Report balanced accuracy, ROC-AUC and kappa with a spread across folds.
- Tune hyperparameters inside nested cross-validation and explain why.
- Name four kinds of leakage, find them in code, and run a shuffle test.
- Reduce dimensions with PCA or LDA and say what each one optimises.

## After Phase 2

Phase 3 starts on real EEG: the signal itself, its frequency content, and the
filtering that makes band power measurable. The models from this phase come back in
Phase 4, where the features are covariance matrices and the split is by subject.
