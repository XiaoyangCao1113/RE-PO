# RE-PO

Robust Enhanced Policy Optimization for LLM alignment under noisy preferences.

[Paper](https://repo-alignment.github.io/assets/paper/iclr2026_conference.pdf) | [Project Page](https://repo-alignment.github.io/)

## What This Repository Provides

- DPO and RE-DPO training pipeline
- Extension hooks for new methods/losses

## Installation

```bash
conda create -n repo python=3.10 -y
conda activate repo
cd re-po
pip install -e .
```

## Get Started

### Run DPO

```bash
re-po train --config configs/examples/dpo_reference.yaml --method dpo
```

### Run RE-DPO

```bash
re-po train --config configs/examples/re_dpo_reference.yaml --method re_dpo
```

## Extend Methods

This repository includes built-in `dpo` and `re_dpo`, and supports registering custom methods.

### Integration Steps

1. Copy the extension template: `src/<package>/extensions/example_method.py`.
2. Implement your method factory.
3. Register your method name with the method registry.
4. Run training:

```bash
re-po train --config <your_config.yaml> --method your_method_name
```

### Registry Contract

- Method name keys are normalized to lowercase.
- Built-in methods `dpo` and `re_dpo` cannot be overwritten.
- Your trainer should expose compatible `train`, optional `evaluate`, and `save_model` behavior.

## Citation

```bibtex
@inproceedings{cao2026repo,
  title     = {RE-PO: Robust Enhanced Policy Optimization as a General Framework for LLM Alignment},
  author    = {Cao, Xiaoyang and Xu, Zelai and Guang, Mo and Long, Kaiwen and Bakker, Michiel A. and Wang, Yu and Yu, Chao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026}
}
```

## License

Apache-2.0.
