# Held-out checkpoint evaluation

Run with trusted CIFAR-10 ResNet-18 state dictionaries numbered 0 through 99
in each directory:

```bash
python -m mntd --benign assets/clean --backdoored assets/badnet --output results/badnet --count 100 --seed 0 --epochs 10
```

This CPU test uses BadNets training provenance for positive labels. It does
not establish that a specific trigger activates these models. The stratified
split assigns 60 checkpoints per class to training, 20 to validation and 20
to final testing. Choose the first epoch with maximum validation AUROC and
flag logits strictly above its validation median. Higher logits indicate a
suspected backdoor; chance AUROC is 0.5. No test threshold fitting was used.

Epoch 2 had the highest validation AUROC (0.9975). At its validation median
of approximately -0.02039539, all 20 positive and none of the 20 benign test
checkpoints were flagged. Held-out AUROC, TPR and F1 were 1.0; FPR was 0.0.
With 20 negatives, a single false alarm would change the observed FPR by
five percentage points. Zero observed errors does not establish zero risk.

The protocol covers one seed, attack family and architecture. Shared training
pipelines can leave fingerprints unrelated to a backdoor. No generalization
to other training pipelines or attack families is established. The exact
private checkpoint collection is required to reproduce the numbers.
