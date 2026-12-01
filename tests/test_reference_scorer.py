import numpy as np
import torch

from supermimic.tasks.reference_scorer import (
  CANDIDATES,
  Scorer,
  body_features,
  geometric_choice,
  select,
)


def test_score_requires_observed_landing_and_prefers_original_on_ties():
  x = np.zeros((len(CANDIDATES), 54), dtype=np.float32)
  model = Scorer(x.shape[1])
  with torch.no_grad():
    for parameter in model.parameters():
      parameter.zero_()
    model.net[-1].bias.fill_(1.0)
  assert select(model, x) == 0
  x[:, -15:] = 1.0
  assert select(model, x) == 0
  assert geometric_choice(x) == 0


def test_geometry_prefers_flat_measured_footprint_near_edge():
  x = np.zeros((len(CANDIDATES), 54), dtype=np.float32)
  x[:, -15:] = 1.0
  x[:, -30 + 7] = 0.10
  x[2, -30:-15] = 0
  assert geometric_choice(x) == 2
  x[2, -15:] = 0
  assert geometric_choice(x) == 0


def test_body_context_preserves_candidate_map_and_ignores_world_position():
  rng = np.random.default_rng(7)
  features = rng.normal(size=(6, 54)).astype(np.float32)
  q = np.zeros(36)
  q[3] = 1.0
  vel = np.zeros(35)
  enriched = body_features(features, q, vel)
  np.testing.assert_array_equal(enriched[:, -30:], features[:, -30:])
  q[:2] = [9, -4]
  np.testing.assert_array_equal(enriched, body_features(features, q, vel))


def test_terrain_reference_keeps_identity_and_offsets_both_legs(monkeypatch):
  from pathlib import Path
  from types import SimpleNamespace

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from score_g1_reference import ReferenceProbe

  probe = object.__new__(ReferenceProbe)
  probe.terrain_trajectory = True
  probe.raw = np.zeros((12, 13))
  probe.rot = np.broadcast_to(np.eye(3), (12, 2, 3, 3))
  probe.response = np.broadcast_to(np.eye(3), (12, 2, 3, 3))
  probe.ik = SimpleNamespace(
    qaddr=np.array([[7, 8, 9], [10, 11, 12]]),
    limits=np.tile([-1.0, 1.0], (2, 3, 1)),
  )
  probe.touch_phase = {}
  probe.landing_height = lambda *args: 0.10
  ids = np.array([0, 4, 6, 10])
  key = (0, 4)
  np.testing.assert_array_equal(
    probe.window(ids, {key: (0, 7, 10, CANDIDATES[0])}), probe.raw[ids]
  )
  poses = probe.window(ids, {key: (0, 7, 10, CANDIDATES[3])})
  np.testing.assert_array_equal(poses[[0, -1]], probe.raw[ids[[0, -1]]])
  np.testing.assert_allclose(poses[1:3, :3] + poses[1:3, 10:13], 0.0)
  np.testing.assert_allclose(poses[1:3, :3] + poses[1:3, 7:10], [[0.08, 0, 0.10]] * 2)


def test_outcome_only_ablation_keeps_visibility_and_geometric_eligibility():
  class Fixed(torch.nn.Module):
    force_labels = True

    def forward(self, x):
      return x[:, :3]

  x = np.zeros((6, 54), np.float32)
  x[:, -15:] = 1
  x[2, :3] = [-3, 3, -1]
  model = Fixed()
  assert select(model, x) == 0
  assert select(model, x, outcome_only=True) == 2
  assert select(model, x, np.arange(6) != 2, outcome_only=True) == 0
  x[0, -15:] = 0
  assert select(model, x, outcome_only=True) == 0


def test_missing_support_has_no_position_target_and_zero_control_gate(monkeypatch):
  from pathlib import Path

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from score_g1_reference import repeat_agrees
  from train_g1_reference_scorer import landing_targets

  row = dict(
    ok=False,
    scrape=False,
    support_ok=False,
    survived=True,
    support_frame=None,
    support_margin_cm=None,
  )
  assert repeat_agrees(row, row)
  loaded = dict(
    row,
    support_frame=15,
    support_margin_cm=3,
    x=[0] * 20 + [12],
    landing_offset_m=[0.05, -0.10],
  )
  assert not repeat_agrees(row, loaded)
  assert not repeat_agrees(loaded, dict(loaded, support_frame=18))
  assert not repeat_agrees(loaded, dict(loaded, support_margin_cm=6))
  np.testing.assert_allclose(
    landing_targets([row, loaded, row]), [[0, 0, 0, 0], [1, 0.3, 0.5, -1]]
  )


def test_landing_predictions_condition_scores_and_respect_visibility():
  torch.manual_seed(42)
  model = Scorer(70, force_labels=True, predict_landing=True)
  inputs = torch.randn(6, 70)
  scores, prediction = model(inputs, with_landing=True)
  assert prediction.shape == (6, 4)
  assert torch.autograd.grad(scores.sum(), prediction)[0].abs().sum() > 0
  inputs[:, -15:] = 0
  assert select(model, inputs.numpy()) == 0


def test_projected_selector_uses_predicted_centers_and_preserves_unknown(monkeypatch):
  from pathlib import Path
  from types import SimpleNamespace

  monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
  from eval_g1_reference_scorer import LiveReference

  class Predicted(torch.nn.Module):
    def forward(self, x, *, with_landing=False):
      assert with_landing
      values = x.new_zeros((len(x), 4))
      values[:, 0] = 1
      values[3, 1:3] = x.new_tensor([0.2, 1.0])
      return x.new_zeros((len(x), 3)), values

  probe = object.__new__(LiveReference)
  probe.model = Predicted()
  probe.raw = np.zeros((40, 36))
  probe.landing_axes = np.eye(2)
  probe.landing_centers = np.zeros((len(CANDIDATES), 2))
  probe.moves = {}
  probe.project_foot = True
  data = SimpleNamespace(qpos=torch.zeros(1, 36), qvel=torch.zeros(1, 35))
  data.qpos[:, 3] = 1
  probe.sim = SimpleNamespace(sim=SimpleNamespace(data=data))
  sample_times = []

  def window(ids, moves):
    sample_times.append(ids.tolist())
    return np.zeros((3, 4, 3))

  probe.window = window
  probe.footprint = lambda poses, side: poses
  probe.assess_support = lambda sole: (
    (2, 1, False) if sole[0, :, 0].mean() > 0.09 else (0, 1, True)
  )
  x = np.zeros((6, 54), np.float32)
  x[:, -15:] = 1
  probe.projected_choices = probe.project_choices(x, 0, 12, 0, 24, 35)
  assert sample_times[3] == [14, 17, 19]
  assert probe.choose(x) == 3
  assert probe.choose(x, np.arange(6) != 3) == 0
  probe.assess_support = lambda sole: (-2, 0.5, False)
  assert not probe.project_choices(x, 0, 12, 0, 24, 35)
  x[0, -15:] = 0
  assert not probe.project_choices(x, 0, 12, 0, 24, 35)
