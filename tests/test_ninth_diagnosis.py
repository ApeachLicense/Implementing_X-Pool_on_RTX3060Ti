import unittest

import numpy as np
import torch

from ninth_diagnosis import batch_stats, gradient, select, softmax


class NinthDiagnosisTests(unittest.TestCase):
    def test_exact_teacher_rule(self):
        ids = np.array(['a', 'a', 'b', 'c'])
        rel = np.array([[.5,.9,.6,.4], [.8,.7,.6,.5],
                        [.8,.3,.7,.8], [.1,.2,.3,.4]])
        mask = select(rel, ids)
        expected = np.zeros((4,4), dtype=bool)
        expected[0,2] = expected[2,0] = True
        np.testing.assert_array_equal(mask, expected)
        self.assertFalse(select(np.ones((2,2)), np.array(['a','a'])).any())

    def test_gradient_matches_autograd(self):
        logits = np.array([[4.,3.,-2.],[1.,2.,.7],[0.,2.,3.]])
        mask = np.array([[False,True,False],[False,False,True],[False,False,False]])
        for w in (1., .75, .5, .25, .1, 0.):
            z = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
            if w:
                offset = np.zeros_like(logits)
                offset[mask] = np.log(w)
                a = z + torch.tensor(offset)
            else:
                a = z.masked_fill(torch.tensor(mask), -float('inf'))
            loss = -(a.log_softmax(1).diag().mean()+a.log_softmax(0).diag().mean())/2
            loss.backward()
            np.testing.assert_allclose(gradient(logits,mask,w), z.grad.numpy(),
                                       atol=1e-12, rtol=1e-12)

    def test_mass_and_weight_endpoints(self):
        z = np.array([[3.,2.,1.],[2.,3.,0.],[1.,0.,3.]])
        mask = np.eye(3, k=1, dtype=bool)
        stats = batch_stats(z,mask,np.array(['a','b','c']))
        self.assertGreater(stats['selected_mass'],0.)
        self.assertLessEqual(stats['selected_mass'],stats['negative_mass'])
        self.assertAlmostEqual(stats['sensitivity'][0]['relative_l2'],0.)
        self.assertAlmostEqual(stats['sensitivity'][0]['gradient_cosine'],1.)
        self.assertEqual(stats['sensitivity'][-1]['selected_gradient'],0.)
        self.assertLess(stats['sensitivity'][1]['selected_gradient'],stats['selected_mass'])
        np.testing.assert_allclose(softmax(z,1).sum(1),1.)

    def test_no_selected_pairs(self):
        z = np.eye(2)
        mask = np.zeros((2,2),dtype=bool)
        np.testing.assert_array_equal(gradient(z,mask,1),gradient(z,mask,0))
        stats = batch_stats(z,mask,np.array(['a','b']))
        self.assertEqual(stats['selected_pairs'],0)
        self.assertEqual(stats['selected_mass'],0.)

    def test_numerical_stability(self):
        z = np.array([[1000.,999.],[-1000.,-999.]])
        mask = np.array([[False,True],[True,False]])
        for w in (1.,.75,0.):
            self.assertTrue(np.isfinite(gradient(z,mask,w)).all())


if __name__ == '__main__':
    unittest.main()
