import torch

randTens = torch.rand(7,7)
print(randTens)

randTens2 = torch.rand(1, 7)
print(randTens * randTens2.T)