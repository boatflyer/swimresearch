import unittest
import numpy as np
from swimresearch.analysis.analyze_swimming_drag_work import drag_work, relative_work


class DragWorkTests(unittest.TestCase):
    def test_uniform_speed_and_units(self):
        self.assertAlmostEqual(relative_work([25,25,25,25]),1)
        self.assertAlmostEqual(drag_work([25,25,25,25],50,30),24000)
        self.assertAlmostEqual(drag_work([25],50*.9144,30),30*(50*.9144)**3/25**2)

    def test_work_reference_and_scaling(self):
        times=[24,25,26,25]
        w=drag_work(times,50,30)
        baseline=drag_work([sum(times)/4]*4,50,30)
        self.assertAlmostEqual(relative_work(times),w/baseline)
        self.assertAlmostEqual(drag_work(times,50,60),2*w)
        self.assertAlmostEqual(relative_work([2*t for t in times]),relative_work(times))

    def test_variable_splits_cannot_beat_uniform_model(self):
        rng=np.random.default_rng(7)
        for _ in range(100):
            times=rng.uniform(15,45,4)
            self.assertGreaterEqual(relative_work(times),1)
        with self.assertRaises(ValueError):relative_work([20,0,20])


if __name__ == '__main__':
    unittest.main()
