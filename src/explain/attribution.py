"""Which inputs made the estimate at one point what it is.

The question is asked for one cell, day and depth. Two independent methods answer it, both measured
against "every input at its climatological value":

* integrated gradients: how the output accumulates as the inputs move from climatology to observed;
* SHAP: the Shapley share of each input variable, from switching variables on and off.

Missing-data masks are left as they are, so the attribution is about observed values.
"""

import dataclasses

import numpy as np
import torch

from aquadepth import data
from aquadepth.finetune import window_around
from aquadepth.train import device
from oceandata.domain import load_domain


@dataclasses.dataclass
class Point:
    """One question: model, day, cell and depth, with the input window that is explained.

    By default the window is the whole field, so that the number explained is the number served.
    """

    model: object
    cubes: data.Cubes
    day: np.datetime64
    i: int
    j: int
    depth_index: int
    size: int | None = None  # side of a smaller window, when the whole field does not fit in memory

    def __post_init__(self):
        domain = load_domain()
        rows, columns = domain.lat.size, domain.lon.size
        self.window = window_around(self.i, self.j, self.size or max(rows, columns), rows, columns)
        self.inputs = torch.from_numpy(self.cubes.inputs(self.day, self.window))
        self.row, self.column = self.i - self.window[0], self.j - self.window[1]

    @property
    def channels(self) -> list[str]:
        return list(self.cubes.names)

    def value_maps(self, channel: int) -> list[int]:
        """Positions in the input of one channel's values, one per lag."""
        count = len(self.cubes.names)
        return [2 * count * lag + channel for lag in range(len(self.cubes.lags))]

    def reference(self) -> torch.Tensor:
        """The input with every observed value at its climatology (zero in normalised units)."""
        out = self.inputs.clone()
        for channel in range(len(self.channels)):
            out[self.value_maps(channel)] = 0.0
        return out

    def output(self, batch: torch.Tensor) -> torch.Tensor:
        """The anomaly (degrees C) at the point, for a batch of inputs."""
        network = self.model.network.to(device()).eval()
        out = network(batch.to(device()))
        if out.ndim == 5:
            out = out[:, :, out.shape[2] // 2]
        return out[:, self.depth_index, self.row, self.column].float() * float(self.model.scale[self.depth_index])

    def value(self) -> float:
        with torch.no_grad():
            return float(self.output(self.inputs[None])[0])


def integrated_gradients(point: Point, steps: int = 32) -> dict:
    """Attribution per variable (degrees C) and a map of where it came from."""
    from captum.attr import IntegratedGradients

    method = IntegratedGradients(point.output)
    inputs = point.inputs[None].to(device())
    baseline = point.reference()[None].to(device())
    attributions, gap = method.attribute(inputs, baselines=baseline, n_steps=steps, internal_batch_size=4,
                                         return_convergence_delta=True)
    per_map = attributions[0].detach().cpu()
    per_channel = {name: float(per_map[point.value_maps(k)].sum()) for k, name in enumerate(point.channels)}
    spatial = sum(per_map[point.value_maps(k)].sum(dim=0) for k in range(len(point.channels)))
    return {"variables": per_channel, "map": spatial.numpy(), "window": point.window,
            "error": float(gap.abs().max())}


def shap_values(point: Point, evaluations: int | None = None) -> dict:
    """Shapley share of each variable (degrees C). Only variables with data take part."""
    import shap

    count = len(point.channels)
    present = [k for k in range(count)
               if point.inputs[[m + count for m in point.value_maps(k)]].any()]
    if not present:
        return {"variables": {name: 0.0 for name in point.channels}}
    reference = point.reference()

    def model_of_switches(switches: np.ndarray) -> np.ndarray:
        outputs = []
        for start in range(0, len(switches), 8):
            batch = reference.repeat(len(switches[start:start + 8]), 1, 1, 1)
            for row, switch in enumerate(switches[start:start + 8]):
                for position, on in zip(present, switch):
                    if on:
                        maps = point.value_maps(position)
                        batch[row, maps] = point.inputs[maps]
            with torch.no_grad():
                outputs.append(point.output(batch).cpu().numpy())
        return np.concatenate(outputs)

    masker = shap.maskers.Independent(np.zeros((1, len(present))), max_samples=1)
    explainer = shap.explainers.Permutation(model_of_switches, masker, seed=0)
    budget = evaluations or max(20 * len(present) + 1, 2 * len(present) + 1)
    result = explainer(np.ones((1, len(present))), max_evals=budget, silent=True)
    shares = {name: 0.0 for name in point.channels}
    for position, value in zip(present, result.values[0]):
        shares[point.channels[position]] = float(value)
    return {"variables": shares}


def explain(point: Point) -> dict:
    """Both methods side by side. Falls back to a training-sized window if the card is full."""
    try:
        return _both(point)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return _both(dataclasses.replace(point, size=point.model.settings["patch"]))


def _both(point: Point) -> dict:
    gradients = integrated_gradients(point)
    shapley = shap_values(point)
    return {"anomaly": point.value(), "integrated_gradients": gradients["variables"],
            "shap": shapley["variables"], "map": gradients["map"], "window": gradients["window"],
            "completeness_error": gradients["error"]}
