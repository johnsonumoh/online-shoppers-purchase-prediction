# online-shoppers-purchase-prediction

Predicting which website visits will end in a purchase, so an online shop can focus its ads and offers on the visitors most likely to buy.

**Tools:** Python, pandas, scikit-learn, Plotly

## The question

Most visitors to an online shop do not buy. Can a model find the visits that will, and how many real buyers does it catch?

## Data

- Source: [UCI Machine Learning Repository, Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (Sakar & Kastro, 2018, licence CC BY 4.0)
- 12,330 website visits, 17 features plus the target, no missing values
- Target: `Revenue` (did the visit end in a purchase?)
- Only about 15.5% of visits end in a purchase, so the classes are very uneven

## Data cleaning

- Found **125 duplicate rows** and dropped them. I looked at them first: all 201 rows in the duplicate groups were non-buyers with tiny 1-page, 0-second bounce visits. Removing them cleaned up repeat noise without losing a single real buyer.
- 12,205 visits left (15.6% buyers).
- Turned the text columns (`Month`, `VisitorType`) into 0/1 columns, giving 26 features.
- Split 80/20 with `stratify` so train and test have the same buyer share (9,764 train, 2,441 test, `random_state=42`).
- Scaled using the training data only, to avoid leaking test information.

## Why accuracy is the wrong score here

A "lazy" model that says "no purchase" for every visit is already **84.4% accurate** and finds **0** buyers. So I judged models by:

- **Recall:** of all real buyers, how many did the model find?
- **Precision:** when the model says "buyer", how often is it right?

A missed buyer is a lost sale. A false alarm is only a cheap wasted ad. So recall matters more in this project, as long as precision stays reasonable.

## Method

1. Built the lazy baseline.
2. Trained a plain logistic regression (recall only 41.6%).
3. Told the model that buyers matter more (`class_weight='balanced'`), which raised recall a lot.
4. Used 5-fold cross-validation (scaling inside a pipeline, training data only) to check the result was stable.
5. Compared a balanced random forest against balanced logistic regression.
6. Tested the chosen model on the test set **once**.

## Results

| Model | Accuracy | Recall | Precision | Missed buyers | False alarms |
|---|---|---|---|---|---|
| Baseline (always "no") | 84.4% | 0% | n/a | 382 | 0 |
| Logistic regression | 88.9% | 41.6% | 77.2% | 223 | 47 |
| Logistic regression (balanced) | 85.1% | 78.5% | 51.6% | 82 | 281 |
| **Random forest (balanced)** | **89.0%** | **74.9%** | **62.3%** | **96** | **173** |

(Test set: 2,441 visits, of which 382 are real buyers.)

5-fold cross-validation on the training data:

| Model | Mean recall | Mean precision |
|---|---|---|
| Logistic regression | 0.376 | not measured |
| Logistic regression (balanced) | 0.759 | 0.519 |
| Random forest (balanced) | 0.765 | 0.620 |

## Why I chose the random forest

I chose the balanced random forest because it gives nearly the same high recall (about 75%) as balanced logistic regression, while boosting precision by over 10 points (108 fewer false alarms, which means fewer wasted ads).

## What drives a purchase

`PageValues` was by far the strongest feature, followed by `ExitRates`, `ProductRelated_Duration`, `ProductRelated` and `BounceRates`.

## Honest notes

- **Stable result:** the final test (recall 0.749, precision 0.623) matched the cross-validation (0.765 and 0.620), so the score was not a lucky split.
- **Possible shortcut:** `PageValues` is a Google Analytics number based on pages tied to completed purchases, so it may partly "know" the answer. In a real shop I would need to check that it is available before the visit ends. A good next test is to drop it and see how much recall falls.
- **Fewer buyers found than the balanced linear model, on purpose:** the forest finds 286 of 382 buyers, against 300 for balanced logistic regression, but sends 108 fewer false alarms.
- I tried only one forest setting (`min_samples_leaf=5`, taken from my earlier project) and did not tune it.
- I kept the default 0.5 cut-off. A different cut-off would trade recall against precision.

## Limits

- One shop, one year of data, so the results may not carry over to another shop.
- I do not know the real cost of an ad or the real value of a sale, so the best balance between recall and precision is an assumption.
- This is a learning project, not a production system.

## Charts

<img width="829" height="279" alt="image" src="https://github.com/user-attachments/assets/b7bbdaae-2b86-4d11-a85c-7878edbc1219" />
<img width="807" height="278" alt="image" src="https://github.com/user-attachments/assets/c92481a9-5db6-4825-89da-c1a1e9760f4d" />


## Files

- Online_shoppers_purchase_prediction.ipynb`: the full analysis, runs top to bottom
- `online_shoppers_intention.csv`: the data (https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)

## What I learned

- A model that does nothing can score 84% accuracy, so always build a baseline first.
- Pick the score that matches the real cost of a mistake (here, recall).
- Scale inside the cross-validation, so the test data never leaks into training.
