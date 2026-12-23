{% if cookiecutter.task == "classification" %}
class TabularEstimator(ClassifierMixin, BaseEstimator):
{% else %}
class TabularEstimator(RegressorMixin, BaseEstimator):
{% endif %}
    """Train `TabularNetwork` through the scikit-learn estimator interface."""

{% include "common/network_settings.py" %}

    def fit(self, X: Any, y: Any, split_values: pd.Series | None = None) -> Self:  # noqa: N803
        """Train with early stopping on rows held out from the training data.

        Args:
            X: Preprocessed training features.
            y: Target values.
            split_values: Group or time of each row, unless the strategy is random.

        Returns:
            The fitted estimator.
        """
        seed_everything(self.seed)
        device = choose_device(self.device)
        features = np.asarray(X, dtype=np.float32)
        labels = np.asarray(y)
        fit_rows, validation_rows = holdout_indices(
            self.split_strategy,
            pd.Series(labels),
            split_values,
            test_size=self.validation_fraction,
            seed=self.seed,
        )
{% if cookiecutter.task == "classification" %}
        self.classes_, codes = np.unique(labels, return_inverse=True)
        n_outputs = len(self.classes_)
        targets = torch.as_tensor(codes, dtype=torch.long)
        loss_function: nn.Module = nn.CrossEntropyLoss()
{% else %}
        values = labels.astype(np.float64)
        self.target_mean_ = float(values[fit_rows].mean())
        self.target_scale_ = float(values[fit_rows].std()) or 1.0
        n_outputs = 1
        scaled = (values - self.target_mean_) / self.target_scale_
        targets = torch.as_tensor(scaled, dtype=torch.float32).unsqueeze(1)
        loss_function: nn.Module = nn.MSELoss()
{% endif %}
        inputs = torch.as_tensor(features)
        self.n_features_in_ = features.shape[1]
        self.n_outputs_ = n_outputs
        network = TabularNetwork(**self.architecture()).to(device)
        self._train(
            network,
            loss_function,
            (inputs[fit_rows].to(device), targets[fit_rows].to(device)),
            (inputs[validation_rows].to(device), targets[validation_rows].to(device)),
        )
        self.device_ = device.type
        # Predict on the CPU, so a reloaded model gives the same results.
        self.network_ = network.cpu().eval()
        return self

{% include "common/network_training.py" %}

{% if cookiecutter.task == "classification" %}
    def predict_proba(self, X: Any) -> np.ndarray:  # noqa: N803
        """Predict the probability of every class.

        Args:
            X: Preprocessed features.

        Returns:
            One row per example and one column per class.
        """
        return np.asarray(self._outputs(X).softmax(dim=1).numpy())

    def predict(self, X: Any) -> np.ndarray:  # noqa: N803
        """Predict the most likely class.

        Args:
            X: Preprocessed features.

        Returns:
            One label per example.
        """
        return np.asarray(self.classes_[self.predict_proba(X).argmax(axis=1)])
{% else %}
    def predict(self, X: Any) -> np.ndarray:  # noqa: N803
        """Predict the target value.

        Args:
            X: Preprocessed features.

        Returns:
            One value per example.
        """
        scaled = self._outputs(X).squeeze(1).numpy()
        return np.asarray(scaled * self.target_scale_ + self.target_mean_)
{% endif %}

{% include "common/network_architecture.py" %}

    def save(self, folder: Path) -> None:
        """Write the weights and everything needed to rebuild the network.

        Args:
            folder: Existing model folder.
        """
        torch.save(self.network_.state_dict(), folder / "network.pt")
        write_json(
            folder / "architecture.json",
            {
                "architecture": self.architecture(),
                "settings": {**self.get_params(), "hidden_sizes": list(self.hidden_sizes)},
{% if cookiecutter.task == "classification" %}
                "classes": self.classes_.tolist(),
{% else %}
                "target_mean": self.target_mean_,
                "target_scale": self.target_scale_,
{% endif %}
                "device": self.device_,
            },
        )

    @classmethod
    def load(cls, folder: Path) -> Self:
        """Rebuild an estimator on the CPU, wherever it was trained.

        Args:
            folder: Model folder.

        Returns:
            The fitted estimator.
        """
        content = read_json(folder / "architecture.json")
        estimator = cls(**content["settings"])
        estimator.n_features_in_ = content["architecture"]["n_inputs"]
        estimator.n_outputs_ = content["architecture"]["n_outputs"]
{% if cookiecutter.task == "classification" %}
        estimator.classes_ = np.asarray(content["classes"])
{% else %}
        estimator.target_mean_ = content["target_mean"]
        estimator.target_scale_ = content["target_scale"]
{% endif %}
        estimator.device_ = content["device"]
        network = TabularNetwork(**content["architecture"])
        weights = torch.load(folder / "network.pt", map_location="cpu", weights_only=True)
        network.load_state_dict(weights)
        estimator.network_ = network.eval()
        return estimator
