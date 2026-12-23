class WindowForecaster(RegressorMixin, BaseEstimator):
    """Train `TabularNetwork` to predict all steps of a forecast together.

    One input holds the window of past values and the other features of one forecast. The rows of
    the data are single steps, so `index` tells which rows belong together.
    """

{% include "common/network_settings.py" %}

    def _windows(self, values: np.ndarray, index: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Arrange rows by forecast and step, and tell which forecasts have every step."""
        window, step = index["window"].to_numpy(), index["step"].to_numpy()
        result = np.zeros((window.max() + 1, self.n_outputs_, *values.shape[1:]), values.dtype)
        result[window, step] = values
        return result, np.bincount(window) == self.n_outputs_

    def _inputs(self, windows: np.ndarray) -> np.ndarray:
        """Flatten each forecast, taking features that are the same for every step only once."""
        shared = windows[:, 0, ~self.changes_with_step_]
        by_step = windows[:, :, self.changes_with_step_].reshape(len(windows), -1)
        return np.hstack([shared, by_step])

    def fit(self, X: Any, y: Any, index: pd.DataFrame) -> Self:  # noqa: N803
        """Train with early stopping on the latest forecasts of the training data.

        Args:
            X: Preprocessed training features, one row per step.
            y: Target values, relative to the level and scale of each row.
            index: Result of `window_index` for the same rows.

        Returns:
            The fitted estimator.
        """
        seed_everything(self.seed)
        device = choose_device(self.device)
        self.n_outputs_ = int(index["step"].max()) + 1
        windows, complete = self._windows(np.asarray(X, dtype=np.float32), index)
        targets, _ = self._windows(np.asarray(y, dtype=np.float32), index)
        windows, targets = windows[complete], targets[complete]
        origins = index.groupby("window")["origin"].first().to_numpy()[complete]
        moments = np.unique(origins)
        cutoff = moments[int(len(moments) * (1 - self.validation_fraction))]
        # Forecasts that reach past the cutoff would show the network the validation period.
        fit_rows = np.flatnonzero(origins + self.n_outputs_ <= cutoff)
        validation_rows = np.flatnonzero(origins >= cutoff)
        if not len(fit_rows):
            raise ValueError("the training data is too short for early stopping")
        self.changes_with_step_ = (windows != windows[:, :1]).any(axis=(0, 1))
        inputs, outputs = torch.as_tensor(self._inputs(windows)), torch.as_tensor(targets)
        self.n_features_in_ = inputs.shape[1]
        network = TabularNetwork(**self.architecture()).to(device)
        self._train(
            network,
            nn.MSELoss(),
            (inputs[fit_rows].to(device), outputs[fit_rows].to(device)),
            (inputs[validation_rows].to(device), outputs[validation_rows].to(device)),
        )
        self.device_ = device.type
        # Predict on the CPU, so a reloaded model gives the same results.
        self.network_ = network.cpu().eval()
        return self

{% include "common/network_training.py" %}

    def predict(self, X: Any, index: pd.DataFrame) -> np.ndarray:  # noqa: N803
        """Predict every step of complete forecasts.

        Args:
            X: Preprocessed features, one row per step.
            index: Result of `window_index` for the same rows.

        Returns:
            One value per row, relative to its level and scale.
        """
        windows, complete = self._windows(np.asarray(X, dtype=np.float32), index)
        if not complete.all():
            raise ValueError("some forecasts do not have a row for every step")
        outputs = self._outputs(self._inputs(windows)).numpy()
        return np.asarray(outputs[index["window"].to_numpy(), index["step"].to_numpy()])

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
                "changes_with_step": self.changes_with_step_.tolist(),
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
        estimator.changes_with_step_ = np.asarray(content["changes_with_step"])
        estimator.device_ = content["device"]
        network = TabularNetwork(**content["architecture"])
        weights = torch.load(folder / "network.pt", map_location="cpu", weights_only=True)
        network.load_state_dict(weights)
        estimator.network_ = network.eval()
        return estimator
