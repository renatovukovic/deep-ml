import torch

def dropout(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    # TODO: implement inverted dropout
    if training:
        mask = torch.rand(*x.shape) < (1-p)
        dropout_x = x * mask / (1-p) #scale with 1-p to preserve the mean
        return dropout_x

    return x
