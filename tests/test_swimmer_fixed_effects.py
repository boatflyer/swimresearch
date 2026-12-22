"""Check the rank adjustment against a full fixed-effects regression."""
import unittest
from collections import defaultdict
import numpy as np
from swimresearch.analysis.adjust_stroke_swimmer_effects import estimate, demean
from swimresearch.analysis.extend_stroke_correlations import coordinates


class SwimmerFixedEffectsTests(unittest.TestCase):
    def test_estimate_and_cluster_covariance_match_full_dummy_regression(self):
        rng=np.random.default_rng(701)
        skill=rng.normal(size=18)
        cells=[]
        for meet in range(9):
            form=rng.normal(size=18)
            x=skill+form+rng.normal(size=18)*.4
            y=skill+.6*form+rng.normal(size=18)*.8
            cells.append([dict(swimmer=f's{i}',meet=f'm{meet}',x=x[i],y=y[i]) for i in range(18)])
        result=estimate(cells)
        x,y=coordinates(cells)
        people=[r['swimmer'] for c in cells for r in c]
        meets=[r['meet'] for c in cells for r in c]
        labels=sorted(set(people))
        design=np.column_stack([x]+[np.array(people)==p for p in labels])
        inverse=np.linalg.inv(design.T@design)
        coefficients=inverse@design.T@y
        residual=y-design@coefficients
        def meat(groups):
            buckets=defaultdict(lambda:np.zeros(design.shape[1]))
            for row,e,g in zip(design,residual,groups):buckets[g]+=row*e
            total=sum(np.outer(v,v) for v in buckets.values())
            n,k=design.shape;g=len(buckets)
            return total*g/(g-1)*(n-1)/(n-k)
        covariance=inverse@(meat(people)+meat(meets)-meat(list(zip(people,meets))))@inverse
        dummy=design[:,1:]
        rx=x-dummy@np.linalg.lstsq(dummy,x,rcond=None)[0]
        ry=y-dummy@np.linalg.lstsq(dummy,y,rcond=None)[0]
        scale=np.sqrt((rx@rx)/(ry@ry))
        self.assertAlmostEqual(result['within_r'],coefficients[0]*scale,12)
        self.assertAlmostEqual(result['cluster_se'],np.sqrt(covariance[0,0])*scale,12)
        self.assertEqual(result['observations'],162)
        self.assertEqual(result['distinct_identities'],18)

    def test_persistent_skill_offsets_disappear(self):
        groups=np.repeat(np.arange(4),[2,3,4,5])
        v=np.sin(np.arange(len(groups)))
        fixed=np.array([100.,-20.,50.,1.])
        np.testing.assert_allclose(demean(v+fixed[groups],groups),demean(v,groups),atol=2e-14)


if __name__=='__main__':unittest.main()
