# Budgeted Latent Planning

This repository contains the core inference routine for iCEM with Path-Min scoring. It samples temporally correlated action sequences, ranks each sequence by the closest predicted latent state to the goal, and returns the best sequence evaluated across search rounds.

Install the dependencies:

    python -m pip install -r requirements.txt

The following example runs on CPU with a two-dimensional toy model:

```python
import torch
from planner import plan


class ToyDynamics:
    def action_encoder(self, chunks):
        return chunks.reshape(*chunks.shape[:-1], 5, 2).sum(dim=-2)

    def predict(self, history, actions):
        return history + actions


actions = plan(ToyDynamics(), torch.zeros(2), torch.tensor([1.0, -1.0]))
print(actions.shape)  # torch.Size([5, 10])
```

For a compatible latent dynamics model, pass the current and goal observation embeddings on the model's device. The default search evaluates 3,000 plans of five action chunks, each containing five native controls. Convert the returned chunks to native controls with the action scaler used by your model before execution.
