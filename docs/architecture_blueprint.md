# System Architecture & Core Logic Blueprint
**Author:** Aspiring Data Analyst
**Objective:** Design and engineer a Binary Sentiment Text Classifier entirely from scratch using pure Python, explicitly avoiding external frameworks (Scikit-Learn, NLTK, Pandas) to master underlying data mechanics, probability theory, and optimization strategies.

## Phase 1: Text Preprocessing & Tokenization Engine
* **Goal:** Eradicate structural variance and errors from raw text.
* **Logic:** Convert text to absolute lowercase to eliminate case sensitivity. Use an iterative character filter to strip out noise characters (`*`, `"`, `'`, `#`, `.`, `@`) without breaking word boundaries. Tokenize strings into discrete arrays via whitespace splitting.

## Phase 2: Stratified Sampling & Validation Engine
* **Goal:** Eliminate algorithmic bias caused by class imbalances (e.g., 100 positive vs. 80 negative records).
* **Logic:** 
  * Segregate the dataset by label into distinct pools.
  * Dynamically calculate a precise 80/20 slice index per pool.
  * Extract matching ratios from both pools to construct a perfectly balanced, stratified Training and Test set.
  * Implement K-Fold Cross-Validation by shifting the random execution state (seed) across 5 distinct variations to verify model stability and prevent "lucky split" skewing.

## Phase 3: Hashmap Vectorization & Conditional Probabilities
* **Goal:** Train a probabilistic model using Frequency Tables.
* **Logic:**
  * Run nested loops across the clean training slice to count unique elements.
  * Map word-frequency metrics into two independent categorical tracking tables (Positive Hashmap and Negative Hashmap).
  * Establish global baseline class probabilities ($P(\text{Positive})$ and $P(\text{Negative})$).

## Phase 4: Dynamic Prediction Loop & Continuous Learning Governance
* **Goal:** Classify unseen data and evaluate performance safely.
* **Logic:**
  * Parse test sentences. If a word is entirely unknown, **skip it** during active inference to prevent the calculation from zeroing out, avoiding arbitrary Laplace smoothing distortions.
  * Multiply conditional word probabilities to compute the final categorical score.
  * **Governance Rule:** Active learning feedback loops (storing unknown words into training hashmaps based on accurate classifications) must be restricted *strictly* to the internal Train-Test verification cycle. Disable learning completely when predicting on live production data to prevent model drift and confirmation bias.