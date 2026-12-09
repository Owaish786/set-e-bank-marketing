# Set E · Bank Marketing Subscription Prediction

Can a bank identify likely term deposit subscribers **before** placing a marketing call? This project trains three classifiers on the public UCI Bank Marketing sample and returns a yes/no decision with an estimated subscription probability.

The random forest ranked customers best on training cross-validation, with mean average precision of **0.4512**. On 824 held-out contacts, its default cutoff flagged 12 people. Nine subscribed, while another 81 subscribers fell below the cutoff. This makes the cutoff important when planning how many calls to place.

## Run the submission

Use Python 3.12 and a CPU. No GPU, account or dataset download is required. Extract the ZIP or clone the repository. Run the commands from the directory containing this README.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py example.json
```

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\activate.bat` in Command Prompt. The prediction command loads the supplied fitted pipeline. Its example output is:

```json
{"prediction": "no", "probability": 0.025391734244088277, "threshold": 0.5}
```

To reproduce the training, plots, fitted model and metrics, run:

```sh
python train.py
python predict.py example.json
```

For a new prediction, copy `example.json` to `customer.json`, edit its 19 fields and run `python predict.py customer.json`. An optional cutoff can be passed as `--threshold 0.25`. A score equal to the cutoff counts as yes. The script accepts a new category string and reports input errors for missing keys, unexpected keys or invalid types.

### Optional FastAPI endpoint

Start the server from the same environment:

```sh
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

In a second terminal, from the project directory, send the example JSON:

```sh
curl -X POST 'http://127.0.0.1:8000/predict' \
  -H 'Content-Type: application/json' --data-binary @example.json
```

The API and CLI share the same validation and prediction function. Use `/predict?threshold=0.25` for a different cutoff. The interactive form is at `http://127.0.0.1:8000/docs`. Submit a flat JSON object with the keys from `example.json`.

## 1. Data exploration

The semicolon-delimited `data/bank-additional.csv` has 4,119 records, 20 inputs and a yes/no outcome named `y`. There are 451 subscribers and 3,668 non-subscribers. The stratified split reserved 3,295 records for training and 824 for final evaluation. All exploratory plots and profiles below use the **training portion**.

| Training outcome | Contacts | Share |
|---|---:|---:|
| Subscribed | 361 | 10.96% |
| Did not subscribe | 2,934 | 89.04% |

![Training class distribution](artifacts/outcomes.png)

In the training sample, 297 of 2,114 cellular contacts subscribed (14.0%), compared with 64 of 1,181 telephone contacts (5.4%). The occupation chart shows how rates and group sizes can tell different stories. Students had 17 subscriptions in 61 contacts (27.9%), while administrative workers accounted for 107 subscriptions in 816 contacts (13.1%). These are observed associations. The data does not establish that switching a contact channel would change the outcome.

![Training subscription rates by contact channel](artifacts/contact.png)

![Training subscription rates by occupation](artifacts/occupation.png)

Training records have zero null cells. The literal category `unknown` appears in credit default (663), education (129), housing loan (78), personal loan (78), job (28) and marital status (7). It is retained as a separate category. Training ages range from 18 to 86 and contact numbers reach 35. In 3,160 training records, `pdays=999` marks a client with no previous contact. We retain the source encoding. For a linear model, a separate never-contacted indicator would avoid treating 999 as a long elapsed interval.

## 2. Features and leakage controls

| Feature group | Included fields |
|---|---|
| Numeric (9) | age, campaign, pdays, previous, emp.var.rate, cons.price.idx, cons.conf.idx, euribor3m, nr.employed |
| Categorical (10) | job, marital, education, default, housing, loan, contact, month, day_of_week, poutcome |
| Excluded | duration (available after the call), y (the outcome) |

**Reasoning question.** Correlation describes a relationship in historical observations. Availability asks whether the value can be supplied at the moment a decision is made. A finished call’s duration might help explain whether someone subscribed, but a caller cannot know the final duration when selecting the next customer. Training on it would reward a model for using future information. Prior campaign outcomes can be predictive and are already available. For the upcoming call, use its planned contact number, channel, month, weekday and the economic indicators already released by that date.

The split uses `test_size=0.2`, stratification on the outcome and `random_state=42`. Each candidate is a complete scikit-learn pipeline. Its ColumnTransformer median-imputes and standardizes numeric values, and mode-imputes and one-hot encodes categorical values. The encoder uses `handle_unknown="ignore"`, so a novel category contributes zeros in that field’s block. Each training fold fits its own transformations.

## 3. Cross-validation and model choice

The splitter is `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and operates only on training rows. The primary metric is average precision (AP) because the bank needs to rank a small group of likely subscribers. Precision, recall and F1 below use **yes** as the positive class. The table shows fold means.

| Model | Accuracy | Precision | Recall | F1 | AP |
|---|---:|---:|---:|---:|---:|
| Dummy (class prior) | 0.8904 | 0.0000 | 0.0000 | 0.0000 | 0.1096 |
| Logistic regression | 0.8986 | 0.5956 | 0.2327 | 0.3309 | 0.4308 |
| Random forest | 0.9014 | 0.6552 | 0.1995 | 0.3032 | **0.4512** |

The forest had the best mean AP and was refitted on all training rows. It used 200 trees with a minimum leaf size of 6. Logistic regression used C=1 and achieved higher recall and F1 at its default cutoff. A dummy classifier can be about 89% accurate by choosing no for every contact, yet it provides no shortlist of subscribers.

## 4. Final evaluation and error analysis

The selected pipeline was evaluated on the held-out set at a fixed cutoff of 0.50. Among the 824 contacts there were 90 subscribers.

| Accuracy | Precision (yes) | Recall (yes) | F1 (yes) | Average precision |
|---:|---:|---:|---:|---:|
| 89.81% | 75.00% | 10.00% | 0.1765 | 0.4437 |

| Actual outcome | Predicted no | Predicted yes |
|---|---:|---:|
| No | 731 | 3 |
| Yes | 81 | 9 |

**A missed subscription.** The first false negative in the fixed test order was data row 3,454 (counting the first record as 1). It received a probability of 46.15%, just below the 50% cutoff. The model predicted no and the observed outcome was yes. This shows how the cutoff produced the error. It does not tell us which factor caused the client to subscribe.

**Outreach workload.** To illustrate the trade-off, we applied two cutoffs to out-of-fold predictions for all 3,295 training records. Every score was produced by a model that had not trained on that row. These counts illustrate the policy choice; the held-out evaluation above kept the 0.50 cutoff.

| Cutoff | Contacts flagged | Subscribers reached (of 361) | Precision | Recall |
|---|---:|---:|---:|---:|
| 0.50 | 108 | 72 | 66.7% | 19.9% |
| 0.25 | 428 | 190 | 44.4% | 52.6% |

Lowering the cutoff would add 320 calls and identify 118 more observed subscribers in this training illustration. Whether that trade is worthwhile depends on the contact budget and the value of a successful contact. Subscription propensity alone does not measure the incremental effect of making a call.

## 5. Submission files

| Path | Purpose |
|---|---|
| `train.py` | Runs exploration, cross-validation, model selection, final evaluation and serialization |
| `predict.py`, `example.json` | Runs single-record inference with the 19 allowed fields |
| `api.py` | Serves the same fitted pipeline through FastAPI |
| `artifacts/model.joblib` | Complete fitted preprocessing and classification pipeline |
| `artifacts/metrics.json` | Per-fold values, means and standard deviations, held-out metrics, confusion matrix and cutoff comparison |
| `artifacts/*.png`, `artifacts/*.csv` | Three plots, group counts and rates, feature types, missingness and numeric summaries |
| `requirements.txt`, `data/bank-additional.csv` | Pinned dependencies and the public source data |

## 6. Limitations, source and disclosure

The Portuguese marketing campaign sample is historical. A random split cannot measure whether the model generalizes to a later economic period or another institution. Small groups produce uncertain rates. Model probabilities have not been separately calibrated. Check future-period performance and subgroup errors before operational use.

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. The included file is the 4,119-row subset distributed inside `bank-additional.zip`. It was obtained from a public mirror. [UCI dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) · [DOI](https://doi.org/10.24432/C5K306) · [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/) · [CSV mirror](https://github.com/llhthinker/MachineLearningLab/tree/master/UCI%20Bank%20Marketing%20Data%20Set/data/bank-additional)

**AI assistance.** ChatGPT substantially assisted with preparing the data workflow, writing the training, prediction and API code, producing figures, interpreting evaluation results, testing the package and drafting this README. The reported metrics were obtained by executing the project code.
