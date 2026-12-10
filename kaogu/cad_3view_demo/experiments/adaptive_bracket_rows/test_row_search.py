import unittest

import numpy as np

from row_search import choose_noncompeting_rows, propose_rows


class RowSearchTests(unittest.TestCase):
    def test_finds_two_eave_tiers_and_ignores_an_isolated_match(self):
        score = np.zeros((155, 115), dtype=np.float32)
        for row, strength in ((27, .53), (89, .61)):
            for x in (6, 34, 63, 93):
                score[row - 1:row + 2, x:x + 2] = strength
            score[row, 6] += .015
        score[119, 44] = .99
        found = propose_rows(score, template_width_cells=10, template_height_cells=9)
        self.assertEqual(sorted(row.index for row in found), [27, 89])

    def test_same_method_accepts_a_shifted_drawing(self):
        score = np.zeros((100, 75), dtype=np.float32)
        score[47, [10, 35, 60]] = [.49, .47, .48]
        found = propose_rows(score, template_width_cells=8, template_height_cells=7)
        self.assertEqual([row.index for row in found], [47])

    def test_unrelated_horizontal_ink_is_not_a_row(self):
        score = np.full((84, 50), .18, dtype=np.float32)
        score[30:32, :] = .43
        self.assertEqual(propose_rows(score, 7, 6), [])

    def test_competing_templates_do_not_discard_an_independent_tier(self):
        def row(group, left, bottom, ncc):
            return {"group": group, "detections": [
                {"bbox": [left + x, bottom - 28, left + x + 32, bottom], "ncc": ncc}
                for x in (0, 50, 100)
            ]}

        weak = row("weak", 116, 410, .21)
        same_position = row("strong", 118, 402, .43)
        upper = row("weak", 116, 250, .21)
        separate = row("weak", 310, 410, .23)
        self.assertEqual(choose_noncompeting_rows([weak, same_position, upper, separate]),
                         [same_position, upper, separate])


if __name__ == '__main__':
    unittest.main()
