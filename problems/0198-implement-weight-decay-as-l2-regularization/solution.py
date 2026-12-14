import numpy as np
def apply_weight_decay(parameters: list[list[float]], gradients: list[list[float]], 
                       lr: float, weight_decay: float, apply_to_all: list[bool]) -> list[list[float]]:
    """
    Apply weight decay (L2 regularization) to parameters.
    
    Args:
        parameters: List of parameter arrays
        gradients: List of gradient arrays
        lr: Learning rate
        weight_decay: Weight decay factor
        apply_to_all: Boolean list indicating which parameter groups get weight decay
    
    Returns:
        Updated parameters
    """
    # Your code here

    mask = np.asarray(apply_to_all, dtype=float)[:, None]
    gradients = np.asarray(gradients)
    parameters = np.asarray(parameters)
    
    parameters -= lr * (gradients + weight_decay * parameters * mask)

    return parameters.tolist()