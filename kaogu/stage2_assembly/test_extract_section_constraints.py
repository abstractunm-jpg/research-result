import unittest

from extract_section_constraints import compare_supports


class SectionConstraintTests(unittest.TestCase):
    def test_near_level_does_not_hide_section_offset(self):
        first = {"id": "A1", "support": {"h_m": 4.0, "upper_edge_z_m": [4.8, 5.0]}}
        second = {"id": "A2", "support": {"h_m": 6.3, "upper_edge_z_m": [4.9, 5.1]}}
        result, = compare_supports([first, second])
        self.assertEqual(result["separation_in_section_m"], 2.3)
        self.assertEqual(result["level_relation"], "compatible")
        self.assertFalse(result["validates_transfer"])

    def test_distinct_levels_are_separated(self):
        first = {"id": "A1", "support": {"h_m": 4.0, "upper_edge_z_m": [4.8, 5.0]}}
        second = {"id": "A2", "support": {"h_m": 6.3, "upper_edge_z_m": [4.0, 4.2]}}
        result, = compare_supports([first, second])
        self.assertEqual(result["level_relation"], "different")

    def test_axis_without_support_cannot_assert_a_level_relation(self):
        axes = [{"id": "A1", "support": None},
                {"id": "A2", "support": {"h_m": 6.3, "upper_edge_z_m": [4.9, 5.1]}}]
        self.assertEqual(compare_supports(axes), [])


if __name__ == "__main__":
    unittest.main()
