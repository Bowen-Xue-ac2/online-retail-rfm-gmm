"""Synthetic reproducibility checks for top-share cutoff ties.

`top_share_results` keeps a fixed number of shortlist slots. Customers strictly
above the cutoff take one slot each. Customers tied on the cutoff share the
remaining slots with equal probability. Those probabilities are the fractional
expected inclusions, and they must sum to the target slot count. Repeated calls
stay identical because the tie is averaged, not drawn.

The scores and outcomes below are invented. They are not customer records.
"""

import unittest

import numpy as np

from external_validation.validate_external import top_share_results


# Ten customers. Score 3 is tied twice and score 2 is tied four times, so the
# 10% and 40% cutoffs land inside a tie. Inclusion weights are hand-set.
SCORES = np.array([3.0, 3.0, 2.0, 2.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0])
OUTCOMES = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0])
EXPECTED = {
    .10: {
        "selected_customers": 1,
        "expected_repeat_customers": 0.5,
        "observed_repeat_rate": 0.5,
        "tied_at_cutoff": 2,
        "selected_from_tie": 1,
        "inclusion": [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    .20: {
        "selected_customers": 2,
        "expected_repeat_customers": 1.0,
        "observed_repeat_rate": 0.5,
        "tied_at_cutoff": 2,
        "selected_from_tie": 2,
        "inclusion": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    },
    .40: {
        "selected_customers": 4,
        "expected_repeat_customers": 2.0,
        "observed_repeat_rate": 0.5,
        "tied_at_cutoff": 4,
        "selected_from_tie": 2,
        "inclusion": [1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0],
    },
}


def _shortlist(outcomes, scores):
    return list(top_share_results(
        np.asarray(outcomes), {"synthetic": np.asarray(scores, dtype=float)}))


class TopShareCutoffTieTest(unittest.TestCase):
    def test_fractional_inclusion_conserves_target_slot_count(self):
        """Cutoff ties: fractional inclusions sum to the shortlist quota."""
        first = _shortlist(OUTCOMES, SCORES)
        self.assertEqual(first, _shortlist(OUTCOMES, SCORES))
        self.assertEqual([row["selected_share"] for row in first], [.10, .20, .40])

        by_share = {row["selected_share"]: row for row in first}
        for share, spec in EXPECTED.items():
            with self.subTest(share=share):
                inclusion = np.asarray(spec["inclusion"], dtype=float)
                self.assertEqual(float(inclusion.sum()), float(spec["selected_customers"]))
                self.assertEqual(float(inclusion @ OUTCOMES), spec["expected_repeat_customers"])
                self.assertEqual(by_share[share], {
                    "predictor": "synthetic",
                    "selected_share": share,
                    "selected_customers": spec["selected_customers"],
                    "expected_repeat_customers": spec["expected_repeat_customers"],
                    "observed_repeat_rate": spec["observed_repeat_rate"],
                    "tied_at_cutoff": spec["tied_at_cutoff"],
                    "selected_from_tie": spec["selected_from_tie"],
                })

        # Stable input order would count the first four ranked outcomes
        # (1, 0, 1, 1) as three repeats. The tie average keeps two.
        order = np.argsort(-SCORES, kind="mergesort")
        self.assertEqual(int(OUTCOMES[order[:4]].sum()), 3)
        self.assertEqual(by_share[.40]["expected_repeat_customers"], 2.0)

        reversed_rows = _shortlist(OUTCOMES[::-1], SCORES[::-1])
        for row in reversed_rows:
            spec = EXPECTED[row["selected_share"]]
            self.assertEqual(row["expected_repeat_customers"], spec["expected_repeat_customers"])
            self.assertEqual(row["selected_customers"], spec["selected_customers"])
            self.assertEqual(row["tied_at_cutoff"], spec["tied_at_cutoff"])
            self.assertEqual(row["selected_from_tie"], spec["selected_from_tie"])

    def test_scattered_six_customer_tie(self):
        """Small edge: an unsorted tie, with 10% and 20% sharing one slot."""
        scores = np.array([0.0, 2.0, 0.0, 2.0, 1.0, 2.0])
        outcomes = np.array([1, 0, 0, 1, 1, 0])
        # Indexes 1, 3, and 5 share the top score. One slot includes each at 1/3.
        # Two slots include each at 2/3. The score-1 customer stays at weight 0.
        one_slot = np.array([0.0, 1.0 / 3.0, 0.0, 1.0 / 3.0, 0.0, 1.0 / 3.0])
        two_slots = one_slot * 2.0
        self.assertEqual(float(one_slot.sum()), 1.0)
        self.assertEqual(float(two_slots.sum()), 2.0)

        rows = {row["selected_share"]: row for row in _shortlist(outcomes, scores)}
        self.assertEqual(list(rows), [.10, .20, .40])
        self.assertEqual(_shortlist(outcomes, scores), _shortlist(outcomes, scores))
        for share in (.10, .20):
            with self.subTest(share=share):
                row = rows[share]
                self.assertEqual(row["selected_customers"], 1)
                self.assertEqual(row["tied_at_cutoff"], 3)
                self.assertEqual(row["selected_from_tie"], 1)
                self.assertEqual(row["expected_repeat_customers"], float(one_slot @ outcomes))
                self.assertEqual(row["observed_repeat_rate"], row["expected_repeat_customers"])
        row = rows[.40]
        self.assertEqual(row["selected_customers"], 2)
        self.assertEqual(row["tied_at_cutoff"], 3)
        self.assertEqual(row["selected_from_tie"], 2)
        self.assertEqual(row["expected_repeat_customers"], float(two_slots @ outcomes))
        self.assertEqual(row["observed_repeat_rate"], row["expected_repeat_customers"] / 2)

        order = np.argsort(-scores, kind="mergesort")
        self.assertEqual(int(outcomes[order[:1]].sum()), 0)
        self.assertEqual(int(outcomes[order[:2]].sum()), 1)
        self.assertNotEqual(rows[.10]["expected_repeat_customers"], 0.0)
        self.assertNotEqual(rows[.40]["expected_repeat_customers"], 1.0)


if __name__ == "__main__":
    unittest.main()
