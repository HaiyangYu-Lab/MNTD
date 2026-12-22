from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch import nn

from mntd import Detector, epoch, metrics, parse, split


class TestMNTD(unittest.TestCase):
    def test_split(self):
        with TemporaryDirectory() as tmp:
            args = parse(['--benign',tmp+'/a','--backdoored',tmp+'/b','--output',tmp+'/out','--count','10'])
            for d in [args.benign, args.backdoored]:
                d.mkdir()
                for i in range(10):
                    (d/f'{i}.pth').write_text(f'{d.name}{i}')
            groups = split(args, np.random.default_rng(0))
            self.assertEqual([len(g) for g in groups], [12,4,4])
            self.assertEqual(len({h for g in groups for _,_,h in g}),20)
            (args.backdoored/'0.pth').write_text('a0')
            with self.assertRaises(ValueError):
                split(args, np.random.default_rng(0))

    def test_queries_learn(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Flatten(),nn.Linear(3072,10)).requires_grad_(False)
        detector = Detector()
        initial = detector.queries.detach().clone()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.pth'
            torch.save(model.state_dict(), path)
            rows = [(path,1,'')]
            epoch(detector, model, rows, torch.optim.Adam(detector.parameters()))
            self.assertFalse(torch.equal(initial,detector.queries))
            self.assertEqual(epoch(detector,model,rows),epoch(detector,model,rows))

    def test_threshold(self):
        result = metrics([(None,0,None),(None,1,None)], [0,1], 0)
        self.assertEqual(result, dict(auc=1, f1=1, tpr=1, fpr=0))
