# Unimelb COMP90049 KNN Flag Classification

## Acknowledgement

I would like to extend my sincere gratitude to the Unimelb COMP90049 2022S1 teaching team for providing the task description and code framework that this project builds on.

## Project Introduction

This project implements a **K-Nearest Neighbour (KNN)** classifier from scratch to predict the main colour of a national flag, using features of the country and the design of its flag. It compares two distance functions, two voting schemes, two values of K and two feature sets.

## Data

The data is a modified version of the [UCI Flags dataset](https://archive.ics.uci.edu/dataset/40/flags), which was collected primarily from the *Collins Gem Guide to Flags* (1986) and donated by Richard S. Forsyth.

It has 194 instances. Each instance is a national flag with an anonymised identifier (`item1`, `item2`, ...) in the `name` column, 25 integer features and one label. The label, `mainhue`, is the main colour of the flag. The classes are `black`, `blue`, `brown`, `gold`, `green`, `orange`, `red` and `white`.

| Group     | Features |
|-----------|----------|
| Country (5)    | `landmass`, `zone`, `area`, `population`, `language` |
| Structure (20) | `bars`, `stripes`, `colours`, `red`, `green`, `blue`, `gold`, `white`, `black`, `orange`, `circles`, `crosses`, `saltires`, `quarters`, `sunstars`, `crescent`, `triangle`, `icon`, `animate`, `text` |

See [feature_descriptions.csv](data/feature_descriptions.csv) for the meaning of each feature. For Tasks 1 to 4, all features are treated as numeric, including the categorical ones. Task 5 revisits this assumption.

## Project Tasks

### Task 1: Data Loading

- **Task 1.1:** Load the CSV files with Pandas and use the first 150 instances for training and the remaining 44 for testing, without shuffling.
- **Task 1.2:** Create a second feature set with only the structure features. The **full** set has all 25 features and the **structure** set has 20.

### Task 2: Distance Functions

Implement the Manhattan distance and the cosine distance without using library implementations.

### Task 3: Majority Voting and Weighted KNN

Implement a KNN classifier from scratch with majority voting.

- **Ties among distances:** training instances at the same distance keep their original order, so the earlier ones are selected first.
- **Ties in voting:** if two or more classes are tied, the class of the single nearest neighbour is predicted.

Then extend the classifier with inverse distance weighting, selected by the `weighted` parameter. The weight of the $j$-th nearest neighbour at distance $d_j$ is:

$$w_j = \frac{1}{d_j + \epsilon}, \quad \epsilon = 0.00001$$

### Task 4: Evaluation

Measure the test accuracy of all 16 classifiers (2 distances × 2 values of K (1 and 5) × 2 voting schemes × 2 feature sets).

- **Task 4.1:** Evaluate the 8 classifiers on the full feature set.
- **Task 4.2:** Evaluate the 8 classifiers on the structure feature set.

### Task 5: Analysis

- **Task 5.1:** Discuss how suitable the Manhattan and cosine distances are for each feature set, and whether Hamming or Euclidean distance would be a better choice for the structure set.
- **Task 5.2:** Compare weighted KNN with majority voting KNN.
- **Task 5.3:** Compare the distributions of the true and predicted test labels for the majority voting model with Manhattan distance and K=5 on the full feature set.
- **Task 5.4:** Discuss whether accuracy is a suitable evaluation metric for this dataset.

## Results

Test accuracy:

| Distance  | Voting   | Full, K=1 | Full, K=5 | Structure, K=1 | Structure, K=5 |
|-----------|----------|:---------:|:---------:|:--------------:|:--------------:|
| Manhattan | Majority |   0.273   |   0.386   |     0.364      |     0.409      |
| Manhattan | Weighted |   0.273   |   0.364   |     0.364      |   **0.432**    |
| Cosine    | Majority |   0.341   |   0.364   |     0.386      |     0.386      |
| Cosine    | Weighted |   0.341   |   0.295   |     0.386      |     0.386      |

- For each matching configuration, the structure feature set scores higher than the full feature set. A likely reason is that unscaled features dominate the distances on the full set: `area` and `population` account for about 98.6% of the total Manhattan distance.
- Neither majority voting nor weighted voting is consistently better. With K=1 the two always give the same accuracy, as there is only one neighbour.
- The best model is weighted KNN with Manhattan distance and K=5 on the structure set (0.432). However, always predicting `red` (the most common class) also scores 19/44 = 0.432 on the test set, so no model beats this baseline.
- The classes are imbalanced, so accuracy alone says little about performance on the rarer colours.

## Files Structure

- **`knn_flags.ipynb`**: Implementation, evaluation and analysis.
- **`data/`**
  - **`flags_features.csv`**: The 25 features of each instance.
  - **`flags_labels.csv`**: The main colour of each flag.
  - **`feature_descriptions.csv`**: The group, type and meaning of each feature.

## Pipeline


1. Clone the repository.

```bash
git clone https://github.com/fan5211v/Unimelb_COMP90049_KNN_Flag.git
cd Unimelb_COMP90049_KNN_Flag
```

2. Install the required packages.

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
```

3. Run the Jupyter notebook manually or using the command line.

```bash
jupyter notebook knn_flags.ipynb
```
