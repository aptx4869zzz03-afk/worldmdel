"""Budgeted iCEM planning with a trajectory-minimum latent cost."""

import numpy as np
import torch


BUDGET_SLOTS = {1500: 5, 3000: 10, 4500: 15, 9000: 30}


def rollout(model, initial, actions):
    """Official five-step recurrence starting from the cached initial image latent."""
    latent = initial.reshape(1, 1, -1).expand(len(actions), -1, -1).clone()
    for end in range(1, actions.shape[1] + 1):
        embedded = model.action_encoder(actions[:, :end])[:, -3:]
        predicted = model.predict(latent[:, -3:], embedded)[:, -1:]
        latent = torch.cat((latent, predicted), dim=1)
    return latent


def icem_schedule(budget):
    """Schedule newly evaluated trajectories, independent of reused elites."""
    weights = np.maximum(60, 420 * 1.25 ** -np.arange(BUDGET_SLOTS[budget]))
    sizes = np.floor(budget * weights / weights.sum()).astype(int)
    sizes[:budget-sizes.sum()] += 1
    assert sizes.min() >= 60 and sizes.sum() == budget
    return sizes


def colored_noise(amount, horizon, width, block, gen, device):
    # Correlate noise along the native control steps before grouping into chunks.
    n = horizon * block
    x = torch.randn((amount, n, width // block), generator=gen, device=device)
    f = torch.fft.rfftfreq(n, device=device)
    f[0] = f[1]
    gain = 1 / f
    variance = (gain[0].square() + 2 * gain[1:].square().sum() - (gain[-1].square() if n % 2 == 0 else 0)) / n
    return (torch.fft.irfft(torch.fft.rfft(x, dim=1) * gain[None, :, None], n=n, dim=1)
            / variance.sqrt()).reshape(amount, horizon, width)


@torch.no_grad()
def plan(model, initial, goal, *, seed=0, budget=3000, horizon=5,
         block=5, action_dim=2, max_batch=300):
    """Return the best sampled plan as normalized chunks [horizon, block * action_dim].

    The model provides action_encoder(actions) and predict(history, action_embeddings).
    The caller supplies encoded observations on the model's device, then converts
    the normalized plan to native actions using the model's action statistics.
    """
    gen = torch.Generator(device=initial.device).manual_seed(seed)
    width = block * action_dim
    mean = torch.zeros((horizon, width), device=initial.device)
    std = torch.ones_like(mean)
    best_cost = torch.full((), float("inf"), device=initial.device)
    best_plan = mean
    kept = None

    for count in icem_schedule(budget):
        noise = colored_noise(int(count), horizon, width, block, gen, initial.device)
        batch = mean + std * noise
        batch[0] = mean
        future = torch.cat([rollout(model, initial, part)[:, 1:]
                            for part in batch.split(max_batch)])
        costs = (future - goal.reshape(1, 1, -1)).square().sum(dim=-1).amin(dim=-1)
        value, index = costs.min(dim=0)
        best_plan = torch.where(value < best_cost, batch[index], best_plan)
        best_cost = torch.minimum(value, best_cost)

        if kept is not None:
            batch = torch.cat((batch, kept[0]))
            costs = torch.cat((costs, kept[1]))
        elite_costs, indices = costs.topk(30, largest=False)
        elites = batch[indices]
        mean, std = elites.mean(dim=0), elites.std(dim=0).clamp_min(0.05)
        kept = elites[:9], elite_costs[:9]

    return best_plan
