    def __init__(
        self,
        *,
        hidden_sizes: tuple[int, ...] | list[int] = (32,),
        dropout: float = 0.1,
        learning_rate: float = 0.01,
        weight_decay: float = 0.0001,
        batch_size: int = 64,
        max_epochs: int = 100,
        patience: int = 10,
        validation_fraction: float = 0.2,
{% if cookiecutter.task != "forecasting" %}
        split_strategy: str = "random",
{% endif %}
        seed: int = 0,
        device: str = "auto",
    ) -> None:
        """Store the settings, as scikit-learn requires.

        Args:
            hidden_sizes: Width of each hidden layer.
            dropout: Fraction of hidden values dropped during training.
            learning_rate: Step size of the optimizer.
            weight_decay: Strength of the regularization.
            batch_size: {{ "Forecasts" if cookiecutter.task == "forecasting" else "Rows" }} per training step.
            max_epochs: Maximum number of passes over the training {{ "data" if cookiecutter.task == "forecasting" else "rows" }}.
            patience: Epochs without improvement before training stops.
            validation_fraction: Part of the training {{ "periods" if cookiecutter.task == "forecasting" else "rows" }} used for early stopping.
{% if cookiecutter.task != "forecasting" %}
            split_strategy: The project's split strategy.
{% endif %}
            seed: Random seed.
            device: `auto`, `cpu`, `mps` or `cuda`.
        """
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
{% if cookiecutter.task != "forecasting" %}
        self.split_strategy = split_strategy
{% endif %}
        self.seed = seed
        self.device = device
