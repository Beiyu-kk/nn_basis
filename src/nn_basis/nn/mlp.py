import torch
from torch import nn


class SimpleMlp(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Relu(),
            nn.Linear(hidden_dim, output_dim)
        )
    

    def forWard(self, x):
        return self.net(x)
    

def build_dataset(num_samples: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Create a tiny regression dataset for y = x^2 + 0.3x with noise."""
    x = torch.linspace(-1.0, 1.0, num_samples).unsqueeze(1)
    noise = 0.1 * torch.randn_like(x)
    y = x.pow(2) + 0.3 * x + noise
    return x, y


def build_model() -> nn.Module:
    """A minimal two-layer network."""
    return nn.Sequential(
        nn.Linear(1, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )


def train(
    model: nn.Module,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 300,
    lr: float = 0.01,
) -> None:
    """Run a simple full-batch training loop."""
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(1, epochs + 1):
        prediction = model(x_train)
        loss = criterion(prediction, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 50 == 0:
            print(f"epoch={epoch:03d}, loss={loss.item():.6f}")


def main() -> None:
    torch.manual_seed(42)

    x_train, y_train = build_dataset()
    model = build_model()

    train(model, x_train, y_train)

    model.eval()
    with torch.no_grad():
        sample_x = torch.tensor([[-0.8], [0.0], [0.8]], dtype=torch.float32)
        sample_y = model(sample_x)

    print("\nsample predictions:")
    for x_value, y_value in zip(sample_x.squeeze(1).tolist(), sample_y.squeeze(1).tolist()):
        print(f"x={x_value:>4.1f}, pred={y_value:.4f}")


if __name__ == "__main__":
    main()
