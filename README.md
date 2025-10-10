# Embedding Reliability for Unsupervised Classification of GRB progenitors from Prompt gamma-ray Emission

This repository provides a simple tool to **evaluate the reliability of embeddings produced by dimensionality reduction techniques** such as [UMAP](https://umap-learn.readthedocs.io/en/latest/).  
The framework is based on the method introduced by [Xia et al. (scDEED)](https://www.nature.com/articles/s41467-024-45891-y): we developed a python-based framework for evaluating the **reliability score** for each data point, quantifying how trustworthy its embedding is compared to a permutation-based null model. In our case, we apply this model to assess the reliability of the Gamma Ray Bursts embedding found in  [Negro et al.](https://iopscience.iop.org/article/10.3847/1538-4357/ada8a9).

## Authors
Nicoló Cibrario, Michela Negro

## How to cite
If you use this code, either as is or with modifications for your specific application, please provide proper attribution. Here some guidelines:
- Cite this references
     - [Xia et al. (scDEED) 2023](https://www.nature.com/articles/s41467-024-45891-y)
     - [Cibrario et al. 2025](https://github.com/nicolocibrario/embedding_reliability/blob/main/paper_draft.pdf)
     - [Negro et al. 2025](https://iopscience.iop.org/article/10.3847/1538-4357/ada8a9).
- Link this repository: https://github.com/nicolocibrario/embedding_reliability/
- Link to Zenodo: [nicolocibrario/embedding_reliability](10.5281/zenodo.17315253)

## Method Overview

For each data point:
1. Identify its *k* nearest neighbors in the **original space** and in the **embedding space**.
2. Compute distances in the embedding space to both neighbor sets.
3. Measure the **Pearson correlation** between these two distance vectors.
4. Compare the observed correlation with a **null distribution** obtained by permuting the original data and re-running UMAP.
5. Assign a **reliability label**:
   - `+1` → **Trustworthy** (embedding preserves neighborhood beyond chance)  
   - `0` → **Intermediate** (uncertain reliability)  
   - `-1` → **Dubious** (embedding inconsistent with original space)
  

Main dependencies:
numpy
matplotlib
scikit-learn
umap-learn
scipy

## Usage
**1. Prepare your dataset**

Load your dataset into a NumPy array of shape:

`(n_samples, n_features)`

You can replace the provided dataset loader (upload_dataset) with your own function.

**2. Fine tune UMAP and scDEED parameters**

**3. Run the main script**

`python main.py`

This will:
   - Run UMAP on the dataset
   - Compute reliability scores
   - Plot the embedding with points colored by reliability


