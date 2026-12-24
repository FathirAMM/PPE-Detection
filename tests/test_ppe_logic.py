import unittest

from ppe_logic import (
    ComplianceSummary, assign_ppe, frame_step, order_people,
    overlap_fraction, progress_fraction, status_markdown,
)


class OverlapTests(unittest.TestCase):
    def test_inside_outside_partial(self):
        person = (0, 0, 100, 200)
        self.assertEqual(overlap_fraction(person, (10, 10, 30, 30)), 1.0)
        self.assertEqual(overlap_fraction(person, (150, 0, 170, 20)), 0.0)
        self.assertAlmostEqual(overlap_fraction(person, (90, 0, 110, 10)), 0.5)

    def test_zero_area_item(self):
        self.assertEqual(overlap_fraction((0, 0, 10, 10), (5, 5, 5, 5)), 0.0)


class AssignTests(unittest.TestCase):
    def test_item_goes_to_best_person_only(self):
        left, right = (0, 0, 100, 200), (60, 0, 160, 200)
        # helmet is 100% inside the left box and 75% inside the right one;
        # the old code counted it for both people
        status = assign_ppe([left, right], [("helmet", (50, 0, 90, 20))])
        self.assertEqual([s["helmet"] for s in status], [True, False])

    def test_threshold_and_unknown_names(self):
        person = (0, 0, 100, 200)
        status = assign_ppe([person], [("gloves", (90, 0, 110, 10)), ("hat", (0, 0, 5, 5))])
        self.assertFalse(status[0]["gloves"])
        self.assertNotIn("hat", status[0])

    def test_no_people(self):
        self.assertEqual(assign_ppe([], [("helmet", (0, 0, 1, 1))]), [])


class HelperTests(unittest.TestCase):
    def test_order_left_to_right(self):
        self.assertEqual(order_people([(50, 0, 60, 1), (0, 0, 10, 1)])[0][0], 0)

    def test_frame_step_never_zero(self):
        self.assertEqual(frame_step(1), 1)
        self.assertEqual(frame_step(0), 1)
        self.assertEqual(frame_step(30), 15)

    def test_progress_clamped(self):
        self.assertEqual(progress_fraction(150, 100), 1.0)
        self.assertEqual(progress_fraction(0, 0), 0.0)

    def test_markdown(self):
        self.assertIn("No persons", status_markdown([]))
        text = status_markdown([{"helmet": True, "gloves": False}])
        self.assertIn("Person 1", text)
        self.assertIn("helmet: **✓**", text)


class SummaryTests(unittest.TestCase):
    def test_rates_and_timeline(self):
        full = {k: True for k in ("safety vest", "helmet", "gloves", "goggles", "shoes")}
        no_helmet = dict(full, helmet=False)
        s = ComplianceSummary()
        s.add_frame([full, no_helmet], 0.0)
        s.add_frame([], 0.5)
        s.add_frame([full], 1.0)
        self.assertEqual(s.frames, 3)
        self.assertEqual(s.frames_with_people, 2)
        self.assertEqual(s.frames_with_violation, 1)
        self.assertAlmostEqual(s.rate("helmet"), 2 / 3)
        self.assertEqual(s.rate("gloves"), 1.0)
        rows = {r["item"]: r for r in s.rows()}
        self.assertEqual(rows["helmet"]["compliance_%"], 66.7)
        self.assertIn("0.0,2,1", s.timeline_csv())

    def test_empty(self):
        self.assertEqual(ComplianceSummary().rate("helmet"), 0.0)


if __name__ == "__main__":
    unittest.main()
