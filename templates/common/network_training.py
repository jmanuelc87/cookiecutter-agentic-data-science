    def _train(
        self,
        network: TabularNetwork,
        loss_function: nn.Module,
        training: tuple[Tensor, Tensor],
        validation: tuple[Tensor, Tensor],
    ) -> None:
        optimizer = torch.optim.AdamW(
            network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        shuffler = torch.Generator().manual_seed(self.seed)
        inputs, targets = training
        best_loss, best_state, waited = float("inf"), copy.deepcopy(network.state_dict()), 0
        for epoch in range(self.max_epochs):
            network.train()
            for rows in torch.randperm(len(inputs), generator=shuffler).split(self.batch_size):
                chosen = rows.to(inputs.device)
                optimizer.zero_grad()
                loss_function(network(inputs[chosen]), targets[chosen]).backward()
                optimizer.step()
            network.eval()
            with torch.no_grad():
                loss = float(loss_function(network(validation[0]), validation[1]))
            self.n_epochs_ = epoch + 1
            if loss < best_loss:
                best_loss, best_state, waited = loss, copy.deepcopy(network.state_dict()), 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
        network.load_state_dict(best_state)

    def _outputs(self, X: Any) -> Tensor:  # noqa: N803
        with torch.no_grad():
            outputs: Tensor = self.network_(torch.as_tensor(np.asarray(X, dtype=np.float32)))
        return outputs.double()
