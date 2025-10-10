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

plt.rc("text", usetex=True)
plt.rc("font", family="serif", size=16)


def permuted_umap(X_orig, num_permutations, NN, MD, n_components, LOC_CON, NEPOCHS, LR, M, k):
    n_samples = X_orig.shape[0]

    # Generate a empty vector which will contains all the null distributions (one for each permutation)
    null_distributions = np.zeros((num_permutations, n_samples))


    for perm in range(num_permutations):
        # Permute distances in the original space
        permuted_original = np.zeros(X_orig.shape)
        for j,row in enumerate(X_orig):
            iii = np.random.permutation(X_orig.shape[1])
            permuted_original[j] = row[iii]

        # Generate the 2D embedding
        reducer = umap.UMAP(n_neighbors=NN, min_dist=MD, n_components=n_components, metric=M, n_epochs=NEPOCHS, local_connectivity=LOC_CON, learning_rate=LR)
        permuted_latent = reducer.fit_transform(permuted_original)

        # Same as with the actual dataset: evaluate the pearson correlation of distances between original and embedded space
        dist_orig = pairwise_distances(permuted_original)
        dist_latent = pairwise_distances(permuted_latent)
        for i in range(n_samples):
            closest_orig_indices = np.argsort(dist_orig[i])[1:k + 1]
            closest_latent_indices = np.argsort(dist_latent[i])[1:k + 1]
            null_distributions[perm, i], _ = pearsonr(dist_latent[i][closest_orig_indices], dist_latent[i][closest_latent_indices]) 

    return null_distributions

def plot_distributions(correlation_vector, null_distributions, percentile_5, percentile_95):
    bins = 200
    range_hist = [-0.25, 1]
    my_hist, bin_edges = np.histogram(correlation_vector, bins=bins, range = range_hist, density = True)
    lower_bound = percentile_5
    upper_bound = percentile_95
    # Define colors for tails and center
    lower_tail_color = 'red'
    hist_center_color = '0.5'
    upper_tail_color = 'green'
    colors = []
    for bin_edge in bin_edges:
        if bin_edge < lower_bound:
            colors.append(lower_tail_color)
        elif bin_edge >= upper_bound:
            colors.append(upper_tail_color)  
        else:
            colors.append(hist_center_color)
    plt.figure(figsize = (8,6))
    plt.bar(bin_edges[:-1],#+0.005, 
            my_hist, 
            width=np.diff(bin_edges), 
            color=colors, edgecolor = 'none', alpha = 0.5) 
    
    plt.hist(null_distributions, bins=bins, range=range_hist, histtype='step',
            color='black', label='Null distribution', linewidth=2, density=True)
    plt.hist(correlation_vector, bins=bins, range=[-0.25,bin_edges[-1]], histtype='step',
            color='0.5', label='Real dataset', linewidth=4, density=True)
    
    # Add vertical lines
    plt.axvline(x=percentile_95, color='green', label='95th percentile', linewidth=2)
    plt.axvline(x=percentile_5, color='red', label='5th percentile', linewidth=2)
    
    # Labels and legend
    plt.xlabel('Correlation')
    plt.ylabel('Normalized Counts')
    plt.tight_layout()
    plt.legend()
    plt.savefig('/Users/nik/Desktop/fig1.pdf', bbox_inches='tight')


def significativity(X_orig, X_latent, k, NN = 30, MD = 0., LOC_CON = 0.5, NEPOCHS = 1000, LR = 0.001, M = 'euclidean',  num_permutations = 3, plot_ = False):
    """
    Calculate significativity for each event in the latent space distribution (similar to scDEED, https://github.com/JSB-UCLA/scDEED/blob/main)
    - X_orig: np.ndarray, shape (n_samples, N)
        Original high-dimensional data.
    - X_latent: np.ndarray, shape (n_samples, M)
        Low-dimensional latent representation of the data.
    - k: Number of neighbors to consider when evaluating similarities.

    Returns:
    - SIGNIFICATIVITY (1 -> trustworthy, 0 -> ?, -1 -> dubious)
    """

    n_samples = X_orig.shape[0]
    n_components = X_latent.shape[1]
    # Compute pairwise distance matrices
    dist_orig = pairwise_distances(X_orig)
    dist_latent = pairwise_distances(X_latent)
    
    # Array to store Pearson correlations
    correlation_vector = np.zeros(n_samples)

    for i in range(n_samples):
        # Sort distances for each cell to get closest 50% of neighbors
        num_neighbors = k  # closest 50%

        # Get indices of closest 50% neighbors in the original and latent
        closest_orig_indices = np.argsort(dist_orig[i])[1:num_neighbors + 1]
        closest_latent_indices = np.argsort(dist_latent[i])[1:num_neighbors + 1]

        # Extract distances to the closest 50% neighbors (See Pag16 of the paper, step 4)
        closest_orig_distances = dist_latent[i][closest_orig_indices]
        closest_latent_distances = dist_latent[i][closest_latent_indices]

        # Calculate Pearson correlation between the two distance sets
        correlation, _ = pearsonr(closest_orig_distances, closest_latent_distances)
        
        # Store the result
        correlation_vector[i] = correlation

    # Permutation-based null distributions
    null_distributions = permuted_umap(X_orig, num_permutations, NN, MD, n_components, LOC_CON, NEPOCHS, LR, M, k)
            
    # Merge all the null distributions
    null_distributions = null_distributions.flatten()
    percentile_95 = np.percentile(null_distributions, 95)
    percentile_5 = np.percentile(null_distributions, 5)

    significativity = (correlation_vector >= percentile_95).astype(int)
    dub = (correlation_vector <= percentile_5)
    significativity[dub] = -1

    print('Percentage of trustworthy eevents: ', np.sum(significativity == 1)/len(significativity))

    # plot actual and null distribution
    if plot_:
        plot_distributions(correlation_vector, null_distributions, percentile_5, percentile_95)

    return significativity


def upload_dataset():
	"""
	Upload the pre-UMAP dataset
	"""
	print('----------------------------')
	print('Load dataset...')
	hl_1 = np.load(f'l_space_vector_minval5_weightedLoss_Mic_250_short_test+train.npy')
	hl_2 = np.load(f'l_space_vector_minval5_weightedLoss_Mic_250_medium_test+train.npy')
	hl_3 = np.load(f'l_space_vector_minval5_weightedLoss_Mic_200_long_test+train.npy' )

	# Normalization
	hl_1 = (hl_1 - np.min(hl_1)) / (np.max(hl_1) - np.min(hl_1))
	hl_2 = (hl_2 - np.min(hl_2)) / (np.max(hl_2) - np.min(hl_2))
	hl_3 = (hl_3 - np.min(hl_3)) / (np.max(hl_3) - np.min(hl_3)) 

	hl = np.concatenate((hl_1, hl_2, hl_3), axis=1)

	return hl


def upload_dataset_with_names():
    """
    Upload the pre-UMAP dataset
    """
    print('----------------------------')
    print('Load dataset...')
    hl_1 = np.load(f'l_space_vector_minval5_weightedLoss_Mic_250_short_test+train.npy')
    hl_2 = np.load(f'l_space_vector_minval5_weightedLoss_Mic_250_medium_test+train.npy')
    hl_3 = np.load(f'l_space_vector_minval5_weightedLoss_Mic_200_long_test+train.npy' )

    # Normalization
    hl_1 = (hl_1 - np.min(hl_1)) / (np.max(hl_1) - np.min(hl_1))
    hl_2 = (hl_2 - np.min(hl_2)) / (np.max(hl_2) - np.min(hl_2))
    hl_3 = (hl_3 - np.min(hl_3)) / (np.max(hl_3) - np.min(hl_3)) 

    hl = np.concatenate((hl_1, hl_2, hl_3), axis=1)

    name_list = np.load(f'./name_list_minval5_weightedLoss_Mic_test+train.npy', allow_pickle=True)

    return hl, name_list


