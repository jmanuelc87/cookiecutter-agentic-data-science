class AutoencoderDetector(BaseEstimator):
    """Train `TabularNetwork` to reproduce its inputs. Rows it reproduces badly are unusual.

    The middle hidden layer must be narrower than the input, or the network copies every row.
    """

{% include "common/network_settings.py" %}

    def fit(self, X: Any, y: Any = None, split_values: pd.Series | None = None) -> Self:  # noqa: N803
        """Train with early stopping on rows held out from the training data.

        Args:
            X: Preprocessed training features.
            y: Not used. Labels never take part in fitting.
            split_values: Group or time of each row, unless the strategy is random.

        Returns:
            The fitted detector.
        """
        seed_everything(self.seed)
        device = choose_device(self.device)
        features = np.asarray(X, dtype=np.float32)
        fit_rows, validation_rows = holdout_indices(
            self.split_strategy,
            pd.Series(0, index=range(len(features))),
            split_values,
            test_size=self.validation_fraction,
            seed=self.seed,
        )
        inputs = torch.as_tensor(features)
        self.n_features_in_ = self.n_outputs_ = features.shape[1]
        network = TabularNetwork(**self.architecture()).to(device)
        training, validation = inputs[fit_rows].to(device), inputs[validation_rows].to(device)
        self._train(network, nn.MSELoss(), (training, training), (validation, validation))
        self.device_ = device.type
        # Score on the CPU, so a reloaded model gives the same results.
        self.network_ = network.cpu().eval()
        return self

{% include "common/network_training.py" %}

    def score_samples(self, X: Any) -> np.ndarray:  # noqa: N803
        """Score rows in the scikit-learn direction: lower means more unusual.

        Args:
            X: Preprocessed features.

        Returns:
            The negative mean squared reconstruction error of each row.
        """
        error = self._outputs(X).numpy() - np.asarray(X, dtype=np.float32)
        return -np.asarray((error**2).mean(axis=1))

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
                "device": self.device_,
            },
        )

    @classmethod
    def load(cls, folder: Path) -> Self:
        """Rebuild a detector on the CPU, wherever it was trained.

        Args:
            folder: Model folder.

        Returns:
            The fitted detector.
        """
        content = read_json(folder / "architecture.json")
        detector = cls(**content["settings"])
        detector.n_features_in_ = content["architecture"]["n_inputs"]
        detector.n_outputs_ = content["architecture"]["n_outputs"]
        detector.device_ = content["device"]
        network = TabularNetwork(**content["architecture"])
        weights = torch.load(folder / "network.pt", map_location="cpu", weights_only=True)
        network.load_state_dict(weights)
        detector.network_ = network.eval()
        return detector
