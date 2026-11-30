import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    """
    Perform PCA and return the top k principal components.
    
    Args:
        data: Input array of shape (n_samples, n_features)
        k: Number of principal components to return
    
    Returns:
        Principal components of shape (n_features, k), rounded to 4 decimals.
        Each eigenvector's sign is fixed so its first non-zero element is positive.
    """
    #subtract mean on column dimension
    centered_data = data - np.mean(data, axis=0, keepdims=True)

    #divide by std
    std = np.std(centered_data, axis=0, ddof=1, keepdims=True)
    # Avoid division by zero if a column is constant
    std = np.where(std == 0, 1.0, std)
    standardized_data = centered_data / std

    #sample covariance
    covariance_matrix = (standardized_data.T @ standardized_data) / (standardized_data.shape[0] - 1)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)

    #get eigenvectors in descending order
    eigenvectors = eigenvectors[:, ::-1]

    #get the top k eigenvectors as principal components
    top_k = eigenvectors[:, :k]

    #sign convention
    for j in range(k):
        col = top_k[:, j]
        # Find indices where magnitude is meaningfully non-zero
        non_zero = np.flatnonzero(np.abs(col) > 1e-10)
        if len(non_zero) > 0 and col[non_zero[0]] < 0:
            top_k[:, j] = -col

    return np.round(top_k, 4)

