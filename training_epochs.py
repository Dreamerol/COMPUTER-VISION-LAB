import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# A very important concept in NNs to save the trained model's epochs, afterwards you can average the model_epochs' parameters
# to reduce and minimize the error, minimize the standart deviation(noise)

class ScorePredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(3, 5)
        self.second = nn.ReLU()
        self.third = nn.Linear(5, 1)

    def forward(self, x):
        out = self.first(x)
        out = self.second(out)
        out = self.third(out)
        return out

if __name__ == "__main__":
    torch.manual_seed(0)
    # an example: the score is a sum of three numbers with weights
    X = torch.rand([64, 3])
    Y = X @ torch.tensor([[2.0], [3.0], [1.0]]) + 1

    model = ScorePredictor()
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.05) # first the model, then the optimizer with its parameters
    os.makedirs("epochs", exist_ok=True)

    for epoch in range(1000):
        prediction = model(X)
        loss = criterion(prediction, Y)
        # clean old gradients
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # if we want to save the trained models and their parameters for further operations as avereging model parameters and so on
        if (epoch + 1) % 100 == 0:
            print(epoch + 1, loss.item())
            torch.save(model.state_dict(), f"epochs/{epoch + 1}.pt")
# model.load_state_dict(torch.load(PATH)) also we can load the model
