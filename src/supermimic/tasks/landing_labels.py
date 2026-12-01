"""Describe the first loaded support and preceding edge contacts of a swing."""

import numpy as np


def landing_labels(
  contact,
  upward_force_n,
  body_weight_n,
  margin_cm,
  overhang,
  survived,
  *,
  expected_touch=12,
):
  """Input arrays start at the swing decision and use one sample per control tick."""
  load = np.asarray(upward_force_n) / body_weight_n
  contact = np.asarray(contact, dtype=bool)
  margin = np.asarray(margin_cm)
  # If the foot started planted, wait for liftoff. Never score the old stance.
  airborne = np.flatnonzero(~contact)
  first = int(airborne[0]) + 1 if len(airborne) else len(contact)
  support = None
  for t in range(first, min(expected_touch + 13, len(contact) - 5)):
    sl = slice(t, t + 6)
    if contact[sl].all() and (load[sl] >= 0.15).sum() >= 3 and load[sl].mean() >= 0.25:
      support = t
      break
  stop = min(expected_touch + 13, len(contact)) if support is None else support
  pre = slice(first, stop)
  scrape = bool(np.any(contact[pre] & (load[pre] >= 0.03) & (margin[pre] < 0)))
  m = h = bw = None
  if support is not None:
    sl = slice(support, support + 6)
    m = float(margin[sl].min())
    h = float(np.mean(overhang[sl]))
    bw = float(load[sl].mean())
  safe = bool(support is not None and m >= 1 and h <= 0.25)
  return dict(
    scrape=scrape,
    support_ok=safe,
    support_frame=support,
    support_load_bw=bw,
    support_margin_cm=m,
    support_overhang=h,
    survived=bool(survived),
    ok=bool(survived and safe and not scrape),
  )
