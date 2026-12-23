    def architecture(self) -> dict[str, Any]:
        """Collect the constructor arguments of `TabularNetwork`.

        Returns:
            Arguments that can be stored as JSON.
        """
        return {
            "n_inputs": self.n_features_in_,
            "n_outputs": self.n_outputs_,
            "hidden_sizes": list(self.hidden_sizes),
            "dropout": self.dropout,
        }
