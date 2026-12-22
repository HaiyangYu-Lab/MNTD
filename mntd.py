"""Query-based meta neural trojan detection for torchvision ResNet-18."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn
from torchvision.models import resnet18


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(10, 32, 32, 3) * .001)
        self.head = nn.Sequential(nn.Linear(100, 20), nn.ReLU(), nn.Linear(20, 1))

    def forward(self, classifier):
        logits = classifier(self.queries.permute(0, 3, 1, 2))
        return self.head(logits.flatten()).squeeze()


def split(args, rng):
    groups = [[], [], []]
    seen = set()
    for label, folder in enumerate([args.benign, args.backdoored]):
        for pos, index in enumerate(rng.permutation(args.count)):
            path = folder / f'{index}.pth'
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen:
                raise ValueError('Repeated checkpoint bytes')
            seen.add(digest)
            part = 0 if pos < args.count * 3 // 5 else 1 if pos < args.count * 4 // 5 else 2
            groups[part].append((path, label, digest))
    return groups


def epoch(detector, classifier, records, optimizer=None):
    detector.train(optimizer is not None)
    classifier.train()  # Use query-batch statistics, as in the source adaptation.
    scores = []
    for path, label, _ in records:
        state = torch.load(path, map_location='cpu', weights_only=True)
        classifier.load_state_dict(state)
        with torch.set_grad_enabled(optimizer is not None):
            score = detector(classifier)
            if optimizer is not None:
                optimizer.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(score, score.new_tensor(float(label)))
                loss.backward()
                optimizer.step()
        scores.append(score.item())
    return scores


def metrics(records, scores, threshold):
    labels = np.array([r[1] for r in records])
    positive = np.array(scores) > threshold
    return dict(auc=float(roc_auc_score(labels, scores)), f1=float(f1_score(labels, positive)),
                tpr=float(positive[labels == 1].mean()), fpr=float(positive[labels == 0].mean()))


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('benign', 'backdoored', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--count', type=int, default=100)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = p.parse_args(argv)
    if args.count < 5 or args.epochs < 1:
        p.error('Need at least five checkpoints per class and one epoch')
    return args


def main():
    args = parse()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    train, val, test = split(args, rng)
    report = dict(seed=args.seed, history=[], splits={name: [(p.name,y,h) for p,y,h in rows]
                  for name,rows in zip(('train','val','test'), (train,val,test))})
    detector = Detector().to(args.device)
    classifier = resnet18(num_classes=10).requires_grad_(False).to(args.device)
    optimizer = torch.optim.Adam(detector.parameters(), lr=.001)
    best = -1
    for step in range(args.epochs):
        epoch(detector, classifier, [train[i] for i in rng.permutation(len(train))], optimizer)
        scores = epoch(detector, classifier, val)
        auc = metrics(val, scores, median(scores))['auc']
        report['history'].append(scores)
        if auc > best:
            best = auc
            state = copy.deepcopy(detector.state_dict())
            report.update(epoch=step+1, threshold=median(scores))
        print(step+1, 'validation AUROC', auc, flush=True)
    detector.load_state_dict(state)
    torch.save(state, args.output/'detector.pt')
    scores = epoch(detector, classifier, test)
    report.update(scores=scores, metrics=metrics(test, scores, report['threshold']))
    (args.output/'report.json').write_text(json.dumps(report, allow_nan=False))
    print(report['metrics'])


if __name__ == '__main__':
    main()
