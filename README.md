# MNTD for CIFAR-10 checkpoints

Train a meta-classifier on the logits that labeled classifiers return for ten
learned queries. This adaptation requires both benign and backdoored shadow
checkpoints. It does not need images, triggers or training data.

## Run

Use Linux and Python 3.11 in a fresh conda environment. Poetry uses the active
environment. From the repository root:

```bash
conda create -n mntd python=3.11 -y
conda activate mntd
python -m pip install -r requirements.list.txt
# Alternative: poetry install --no-root
python -m mntd --help
python -m unittest discover -s tests
python -m sphinx -W -b html docs docs/_build
python -m mntd --benign assets/clean --backdoored assets/positive --output results/run --count 100 --seed 0 --epochs 10
```

Each directory should contain `0.pth` through `99.pth` for this example:
trusted raw state dictionaries from `torchvision.models.resnet18(num_classes=10)`
with the default stem. Set `--count` to the number per class. Use separate
training runs for each checkpoint. The loader rejects identical file bytes;
check for reserialized duplicates or related models yourself. The output
directory must be new. It receives learned parameters and a private report.
See [results](RESULTS.md) and `docs/index.rst` for interpretation.

## Provenance

Based on Xu et al., [Detecting AI Trojans Using Meta Neural Analysis](https://arxiv.org/abs/1910.03137),
and the GBD adaptation. [Authors' repository](https://github.com/AI-secure/Meta-Nerual-Trojan-Detection).
This rewrite retains query tuning, batch statistics and the two-layer head.
It introduces stratified splits, validation-based selection and calibration,
and a configurable CLI. The maintainer authorized publication of this standalone adaptation. The cited upstream repository did not provide an explicit license when checked; no upstream license or additional licensing grant is asserted.
