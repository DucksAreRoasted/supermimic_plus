import numpy as np

from supermimic.tasks.contact_edit import ContactEdit, select_edits


def test_lookahead_changes_first_touchdown_only_when_second_requires_it():
  support = np.array([0.0, -0.1, 0.0])
  forward = np.array([1.0, 0.0])
  nominal = ContactEdit(np.array([0.28, 0.1, 0.08]), 0.0, 25)
  advanced = ContactEdit(np.array([0.34, 0.1, 0.08]), 1.0, 25)
  upper = ContactEdit(np.array([0.73, -0.1, 0.16]), 0.0, 25)
  for distance, expected in ((0.73, advanced), (0.63, nominal)):
    upper.point[0] = distance
    args = (
      support,
      [[nominal, advanced], [upper]],
      [0.36, 0.38],
      forward,
      [0, 1],
      0.02,
    )
    one, _ = select_edits(*args, 1)
    two, feasible = select_edits(*args, 2)
    assert one[0] is nominal and two[0] is expected
    assert feasible and two[1] is upper

  args = (support, [[nominal, advanced], []], [0.36, 0.38], forward, [0, 1], 0.02)
  for horizon in (1, 2):
    edits, feasible = select_edits(*args, horizon)
    assert len(edits) == 1 and edits[0] is nominal and not feasible
