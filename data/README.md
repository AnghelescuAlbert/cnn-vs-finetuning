# Data

The data is not included in this repo. The experiments used course-provided Kaggle
versions of two public datasets, with images downscaled:

| Dataset | Closest public source | Classes |
|---|---|---|
| Skin lesions (`moles`) | [HAM10000](https://doi.org/10.7910/DVN/DBW86T) | akiec, bcc, bkl, df, mel, nv, vasc |
| Facial expressions (`faces`) | [RAF-DB, basic emotions](http://www.whdeng.cn/RAF/model1.html) | Surprise, Fear, Disgust, Happiness, Sadness, Anger, Neutral |

Expected layout:

```
data/
├── moles/
│   ├── train.csv      # columns: imagine (file name), diagnostic (class code)
│   ├── train/         # images referenced by train.csv
│   ├── test.csv       # held-out validation split, same columns
│   └── test/
└── faces/
    ├── train.csv      # columns: path (relative to data/faces/), label (1-7, order above)
    └── val.csv        # held-out validation split, same columns
```
