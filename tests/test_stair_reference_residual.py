from pathlib import Path

import numpy as np
import torch

from supermimic.tasks.stair_reference_residual import StairReferenceResidual


def test_untrained_reference_head_is_neutral_and_outputs_are_bounded():
  model = StairReferenceResidual()
  x = torch.randn(12, model.feature_dim)
  assert torch.equal(model(x), torch.zeros(12, 4))
  with torch.no_grad():
    model.model[-1].bias.fill_(100)
  assert model(x).abs().max() <= 1


def test_retouching_the_lower_tread_reduces_whole_task_supervision(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from train_stair_reference_residual import sequence_score

  result = dict(
    first_tread=dict(tick=62, side=1),
    success=True,
    max_double_support_s=0.42,
    geometry=dict(peak_penetration_m=0.001, frames_over_5mm=0),
  )

  def quality(events):
    return sequence_score({"result": dict(result, loaded_events=events)}, 1)

  clean = [[62, 1, 1], [98, 0, 2], [129, 1, 2]]
  assert quality(clean) > quality([*clean[:2], [117, 1, 1], clean[2]])
  assert quality(clean) > quality([clean[0], [92, 0, 1], *clean[1:]])


def test_unknown_or_partial_treads_are_excluded(monkeypatch):
  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from stair_contact_preview import StairContactPreview

  p = StairContactPreview(None, True)
  p.half = np.array([[0.10, 0.037]] * 2)

  def sample(xy):
    heights = np.where(xy[..., 0] >= 0.0, 0.08, 0.0)
    return heights, xy[..., 0] < 0.32

  p.sample = sample
  goal = p.foothold(np.zeros(3), 0, np.array([1, 0]), 0.06, 0.10)
  assert goal is not None and 0.115 <= goal[0] < 0.205
  assert p.foothold(np.array([0.7, 0, 0]), 0, np.array([1, 0]), 0.06, 0.10) is None
