import torch

a = torch.tensor.rand(2, 3)
print(a)

b = torch.linalg.cholesky(a)
print(b)
