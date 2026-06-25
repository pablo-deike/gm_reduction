import torch

a = torch.rand(2, 2) + torch.rand(2, 2).T + 2 * torch.eye(2)
print(a)

b = torch.linalg.cholesky(a)
print(b)
