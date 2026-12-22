MNTD usage
==========

Install the requirements in Python 3.11. With ten raw CIFAR-10 ResNet-18
state dictionaries per directory (``0.pth`` through ``9.pth``), run::

   python -m mntd --benign assets/clean --backdoored assets/positive --count 10 --epochs 1 --output results/small

CPU is the default. Use ``--device cuda`` for a compatible available GPU.
Ten trainable RGB queries feed a frozen classifier. The classifier uses
query batch statistics in all phases, with weights and buffers reloaded per
checkpoint. A 100-to-20 ReLU layer and a scalar head produce a logit.
Adam updates the queries and head with binary cross entropy at rate 0.001.

Per class, the first 60 percent of shuffled checkpoints train the detector,
the next 20 percent select the earliest highest validation AUROC and supply
a median threshold, and the rest measure held-out performance. Scores above
the threshold indicate suspected backdoors. Keep ``detector.pt`` and
``report.json`` private; the latter includes checkpoint fingerprints, splits,
validation history, threshold, test scores and metrics.
