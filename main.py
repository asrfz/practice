import torch

from torch import nn
import matplotlib.pyplot as plt
import numpy as np

# print(torch.__version__ )



weight = 0.7
bias = 0.3

start = 0
end = 1
step = 0.02
X = torch.arange(start, end, step).unsqueeze(dim=1)

y = weight * X + bias

#print(f"X: {X[:5]}")
#print(f"y: {y[:5]}")


train_split = int(0.8 * len(X))
X_train, y_train = X[:train_split], y[:train_split]
X_test, y_test = X[train_split:], y[train_split:]


def plot_predictions(train_data=X_train, 
                     train_labels=y_train, 
                     test_data=X_test, 
                     test_labels=y_test, 
                     predictions=None):
  """
  Plots training data, test data and compares predictions.
  """
  plt.figure(figsize=(10, 7))

  # Helper to ensure 1D numpy arrays for matplotlib
  def _to_1d(x):
    if isinstance(x, torch.Tensor):
      return x.detach().cpu().numpy().ravel()
    return np.ravel(x)

  # Plot training data in blue
  plt.scatter(_to_1d(train_data), _to_1d(train_labels), c="b", s=4, label="Training data")
  
  # Plot test data in green
  plt.scatter(_to_1d(test_data), _to_1d(test_labels), c="g", s=4, label="Testing data")

  if predictions is not None:
    # Plot the predictions in red (predictions were made on the test data)
    plt.scatter(_to_1d(test_data), _to_1d(predictions), c="r", s=4, label="Predictions")

  # Show the legend
  plt.legend(prop={"size": 14});


# Create a Linear Regression model class
class LinearRegressionModel(nn.Module): # <- almost everything in PyTorch is a nn.Module (think of this as neural network lego blocks)
    # intializing model
    def __init__(self):
        super().__init__() # handler function
        # defining model parameters
        self.weights = nn.Parameter(torch.randn(1, # <- start with random weights (this will get adjusted as the model learns)
                                                dtype=torch.float), requires_grad=True) 

        self.bias = nn.Parameter(torch.randn(1, # <- start with random bias (this will get adjusted as the model learns)
                                            dtype=torch.float), # <- PyTorch loves float32 by default
                                requires_grad=True) # <- can we update this value with gradient descent?)

    # Forward defines the computation in the model
    def forward(self, x: torch.Tensor) -> torch.Tensor: # <- "x" is the input data (e.g. training/testing features)
        return self.weights * x + self.bias # <- this is the linear regression formula (y = m*x + b)




torch.manual_seed(42)

model_0 = LinearRegressionModel()
print(list(model_0.parameters()))


with torch.inference_mode():
    y_preds = model_0(X_test)



plot_predictions(predictions=y_preds)
plt.show()