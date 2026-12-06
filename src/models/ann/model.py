
import torch.nn as nn


class IntentANN(nn.Module):

    def __init__(
        self,
        input_dim,
        num_classes,
        hidden_dims=(256, 128),
        dropout=0.3
    ):
        super().__init__()

        layers = []

        current_dim = input_dim

        for hidden_dim in hidden_dims:

            layers.append(
                nn.Linear(current_dim, hidden_dim)
            )

            layers.append(nn.ReLU())

            layers.append(nn.Dropout(dropout))

            current_dim = hidden_dim

        layers.append(
            nn.Linear(current_dim, num_classes)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        return self.network(x)
