from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


class HeadlessTeacherTests(unittest.TestCase):
    def test_synthetic_dataset_separates_entire_layouts_and_is_reproducible(self):
        from tools.generate_headless_teacher import collect

        with TemporaryDirectory() as directory:
            first = Path(directory) / 'first.npz'
            second = Path(directory) / 'second.npz'
            reports = [collect(path, seed=12, count=4, lanes=2, seconds=.25, stride=1,
                               feature_mode='direct-opponent') for path in (first, second)]
            self.assertEqual(reports[0]['training_layouts'], reports[1]['training_layouts'])
            self.assertEqual(len(reports[0]['training_layouts']), 3)
            with np.load(first, allow_pickle=False) as a, np.load(second, allow_pickle=False) as b:
                self.assertEqual(a['x'].shape[1], 96)
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
                training = set(a['session'][a['split'] == 0])
                validation = set(a['session'][a['split'] == 1])
                self.assertTrue(training and validation)
                self.assertFalse(training & validation)


if __name__ == '__main__':
    unittest.main()
