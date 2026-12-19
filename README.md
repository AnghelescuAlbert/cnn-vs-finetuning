# CNN vs. Fine-tuning: Image Classification on Skin Lesions and Facial Expressions

A controlled comparison of three model families (an MLP, a custom CNN and a fine-tuned ImageNet ResNet-18)
on two small, imbalanced 7-class image datasets. Ablation studies isolate the effect of dropout,
batch normalization, data augmentation, class-imbalance handling and learning-rate warmup.

Built with PyTorch, torchvision and Albumentations.

## Results

Held-out validation split. Macro-F1 is reported alongside accuracy because both datasets are heavily
imbalanced (e.g. 67% of the lesion images are a single class).

| Model | Skin lesions: Acc | Skin lesions: Macro-F1 | Faces: Acc | Faces: Macro-F1 |
|---|---|---|---|---|
| MLP (3 hidden layers, 64×64 input) | 36.1% | 0.309 | 59.3% | 0.507 |
| CNN (4 conv blocks + GAP, 96×96) | 43.7% | 0.341 | 45.2% | 0.346 |
| **ResNet-18, fine-tuned (224×224)** | **63.7%** | **0.633** | **78.6%** | **0.714** |

The CNN row is the configuration chosen before the ablations. The ablations below found better
from-scratch settings, e.g. dropping class balancing: 76.5% / 0.487 on lesions, 64.5% / 0.458 on faces.

## Ablation findings

- **Transfer learning made the biggest difference:** ResNet-18's macro-F1 beat the best from-scratch run
  from any experiment, ablations included (lesions 0.633 vs. 0.489, faces 0.714 vs. 0.512).
- **BatchNorm** raised CNN accuracy on lesions from 27.5% to 44.0%.
- **Class balancing can over-correct:** combining a weighted sampler with a class-weighted loss lowered
  both accuracy and macro-F1 for the CNN on both datasets (lesions macro-F1 0.487 → 0.367; the faces CNN
  collapsed from 64.5% to 12.7%). The final faces models use only the weighted loss.
- **Heavy augmentation hurt the small CNN** within a 60-epoch budget (lesions: 54.6% with no augmentation
  vs. 44.6% with all of it), which suggests the model was underfitting rather than overfitting.
- **LR warmup** for fine-tuning had a small, mixed effect (+1.5 points on lesions, −1.1 on faces).

## Repository

```
notebooks/original_experiments.ipynb   original experiments with all outputs and ablations (in Romanian)
src/data.py                            datasets, augmentations, imbalance handling
src/models.py                          MLP, CNN, ResNet-18 factory
src/train.py                           training CLI with the final configuration per model
src/smoke_test.py                      end-to-end check on random images
```

The reported results were produced by the original notebook. `src/` is a cleaned-up English refactor
of the same models and training setup. It is smoke-tested but has not been re-run on the full data.

## Usage

```bash
pip install -r requirements.txt
python -m src.smoke_test                            # no data needed
python -m src.train --model resnet18 --dataset moles
```

`--model` is one of `mlp`, `cnn` or `resnet18`; `--dataset` is `moles` or `faces`.

**Data** (not included): the experiments used course-provided, downscaled versions of
[HAM10000](https://doi.org/10.7910/DVN/DBW86T) (skin lesions) and
[RAF-DB](http://www.whdeng.cn/RAF/model1.html) (basic emotions). Expected layout:

```
data/moles/{train,test}.csv   columns: imagine (file name), diagnostic (class code); images in data/moles/{train,test}/
data/faces/{train,val}.csv    columns: path (relative to data/faces/), label (1-7)
```

---

Built by Albert Anghelescu as a university coursework project.
