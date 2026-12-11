# Evaluation notes

## Reproduce the public demo

Run `python churn.py` with the dependencies in `requirements.txt`. The generator and splits use seed 42. The 1,500 rows are fictional and generated in memory. The test set contains 111 churners and 189 non-churners.

The four models are fit on the same training split. Cutoffs from 0 to 1 are checked on validation, plus an above-1 cutoff to represent no outreach. For a given model, cost ties favor fewer alerts, then a cutoff closer to 0.50. The winning model and cutoff are tested without adjusting either on test results.

## Why report the alert-everyone baseline?

At the selected cutoff, 145 false alerts and 5 missed churners give `145 × ₹150 + 5 × ₹1,800 = ₹30,750`. Alerting everyone produces 189 false alerts and no missed churners, for **₹28,350**.

The cost rule charges for false alerts but not successful contacts with churners, and it doesn't estimate whether an offer changes behavior. That's why this is a comparison under assumptions, not a retention ROI estimate. A model can still be useful if the outreach team has a capacity constraint; this experiment does not choose the best policy for a particular cap.

## What I'd test next

- **Add a realistic contact budget.** Compare policies at the same number of contacts and test how the choice changes as costs vary.
- **Use a time-based test on dated data.** Build features only from events before the prediction date, and define churn over a fixed future window.
- **Test outreach before rollout.** Randomize offers among eligible customers to measure incremental retention and include the cost of every contact.
