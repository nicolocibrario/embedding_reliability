# Autors: Nicolò Cibrario, University of Torino                                #
#         Michela Negro, Louisiana State University                            #
#------------------------------------------------------------------------------#

import os
import numpy as np
from matplotlib import pyplot as plt
from sklearn.metrics import pairwise_distances
from scipy.stats import pearsonr
import umap.umap_ as umap
from sklearn.metrics.pairwise import cosine_similarity
from utils import significativity, upload_dataset


# UMAP parameters
NN = 30
MD = 0.
n_components = 2
M = 'euclidean'
LOC_CON = 0.5
NEPOCHS = 1000
LR = 0.001

# scDEED parameters 
k = 0.5
num_permutations = 1


#Uploading dataset: modify this function to include your dataset
dataset = upload_dataset()
print('Number of events:', dataset.shape[0])
print('Pre-UMAP dimensionality:', dataset.shape[1])
nk = int(dataset.shape[0]*k)

# Applying UMAP 
reducer = umap.UMAP(n_neighbors=NN, min_dist=MD, n_components=2, metric=M, n_epochs=NEPOCHS, local_connectivity=LOC_CON, learning_rate=LR,random_state=100)
X_latent = reducer.fit_transform(dataset)

# Evaluate the reliability of the final embedding
significativity_2D = significativity(dataset, X_latent, nk, NN = NN, MD = MD, LOC_CON = LOC_CON, NEPOCHS = NEPOCHS, LR = LR, M = M,  num_permutations = num_permutations, plot_ = True)


# Plot the final results
fig, ax = plt.subplots(figsize=(9, 7))
# Define colors for each significativity level
colors = {1: 'green', 0: 'silver', -1: 'red'}
labels = {1: 'Trustworthy', 0: 'None', -1: 'Dubious'}

# Map significativity values to colors for the scatter plot
sc = ax.scatter(X_latent[:, 0],
                X_latent[:, 1],
                c=[colors[s] for s in significativity_2D], s=30, alpha=0.7)
# Create custom legend
legend_elements = [plt.Line2D([0], [0], marker='o', color='w', label=labels[key], markerfacecolor=color, markersize=10)
                   for key, color in colors.items()]
ax.legend(handles=legend_elements, loc='lower left', fontsize=12)

ax.set_xlabel('X', fontsize=18)
ax.set_ylabel('Y', fontsize=18)
ax.tick_params(axis='both', which='major', labelsize=18)
plt.tight_layout()
plt.show()





