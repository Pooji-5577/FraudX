# FraudX

[![tests](https://github.com/Pooji-5577/FraudX/actions/workflows/tests.yml/badge.svg)](https://github.com/Pooji-5577/FraudX/actions/workflows/tests.yml)

FraudX is a payment-risk review workspace built for the Razorpay Buildathon AI Risk Manager track. It helps an analyst:

- Find suspicious transactions.
- See the signals behind a fraud score.
- Generate a plain-language evidence report.
- Record an investigation status and notes.
- Demonstrate human-approved capture and refund decisions in Razorpay Test Mode.

The model produces the score and evidence. AI can explain that evidence, but it cannot change the score or take a payment action.

> [!IMPORTANT]
> FraudX is a hackathon prototype, not a production fraud-prevention system. The model is trained on the public IEEE-CIS Fraud Detection dataset (Vesta, via Kaggle) and evaluated on its newest transactions. Those results describe that dataset only; they are not Razorpay or production metrics. FraudX never automatically captures, blocks, or refunds a real payment.

## Quick start

### Requirements

- Python 3.11
- macOS, Linux, or Windows
- OpenMP for XGBoost on macOS: `brew install libomp`

### 1. Install the project

Run these commands from the directory that contains this repository:

```bash
cd FraudX
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows PowerShell activation:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Download the training data

The model trains on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) data from Kaggle. The files are not in this repository: they are about 680 MB and are covered by the competition rules.

1. Sign in to Kaggle and accept the competition rules on the data page.
2. Download `ieee-fraud-detection.zip`.
3. Extract only the two training files into `backend/data/ieee/`:

   ```bash
   mkdir -p backend/data/ieee
   unzip -j ieee-fraud-detection.zip train_transaction.csv train_identity.csv -d backend/data/ieee
   ```

You only need the data to retrain or recompute feature importance. The checked-in model in `backend/models/` lets the API and dashboard run without it.

### 3. Start the API

```bash
python -m uvicorn backend.api.main:app --reload --port 8000
```

The API documentation is available at [http://localhost:8000/docs](http://localhost:8000/docs).

### 4. Start the dashboard

Open a second terminal in the repository, activate the environment, and run:

```bash
SCORING_API_URL=http://localhost:8000 \
streamlit run frontend/app.py --server.port 8501
```

Open [http://localhost:8501](http://localhost:8501).

The app starts in safe demo mode. You do not need Razorpay, Supabase, or Azure OpenAI credentials to browse the demo transactions and model results. Saving case statuses and notes requires the Supabase setup described below.

## What to try first

The sidebar has four pages:

1. **Overview** — See transaction trends, high-risk alerts, model metrics, and the simulated payment-decision workflow.
2. **Transaction explorer** — Search, filter, inspect, and export transactions. You can also upload a CSV and run the trained model.
3. **Transaction investigation** — Review one transaction's score, evidence, case status, notes, report, and grounded chat.
4. **Case management** — View and filter transactions that analysts marked for investigation, confirmed fraud, or false positive.

For a short demo:

1. Open **Overview** and inspect the high-risk transactions.
2. Select **Investigate** on an alert.
3. Generate the full evidence report.
4. After configuring Supabase, change the case status and add a note.
5. Open **Case management** to see the saved case.
6. Return to **Overview** to try the simulated capture, hold, and refund actions.

## What is real and what is simulated?

FraudX keeps its demo, model, and Razorpay flows separate.

| Area | Data source | Behavior |
|---|---|---|
| Dashboard demo | 80 generated UI fixtures | Uses deterministic rule-based display scores. Actions update only the current Streamlit session. These fixtures are still synthetic. |
| Fraud model | IEEE-CIS Fraud Detection (590,540 real, anonymized e-commerce transactions) | Trains and evaluates XGBoost on chronological features and the dataset's real fraud labels. |
| CSV scoring | Analyst-uploaded data in the IEEE-CIS (Kaggle) column format | Sends the batch to FastAPI, calculates XGBoost scores and SHAP evidence, and optionally stores results in Supabase. |
| Razorpay integration | Razorpay Test Mode payments | Loads real Test Mode payment records and supports explicit human-approved capture or refund actions. |
| AI explanation | Existing transaction fields and deterministic evidence | Summarizes supplied facts. It cannot invent missing evidence or initiate a payment action. |

Razorpay payment records are not automatically sent to the model. The model expects Vesta's IEEE-CIS fields (card attributes, billing zip, email domains, the masked `C`, `D`, `M`, `V` and `id_*` columns), which the Razorpay Payments API does not provide, so FraudX does not create a misleading score for those rows.

## How the system works

```text
IEEE-CIS training data or an IEEE-CIS-format CSV
        |
        v
FastAPI scoring service
        |
        +--> chronological feature calculation (pseudo-customer history)
        +--> XGBoost probability
        +--> saved review threshold
        +--> SHAP-backed reasons and evidence
        |
        v
Streamlit reviewer dashboard
        |
        +--> investigate transaction
        +--> create or update case
        +--> add analyst notes
        +--> generate grounded explanation
```

The optional Razorpay flow is separate:

```text
Razorpay Test Mode authorization
        |
        v
Verified payment.authorized webhook
        |
        v
Pending human review
        |
        +--> approve and capture
        +--> confirm fraud and withhold capture
        +--> refund if already captured
```

There is no Razorpay API operation called "block payment." FraudX demonstrates a hold by using Manual Capture and not capturing an authorization until a reviewer approves it.

## Dashboard pages

### Overview

Overview is the command center. It includes:

- A four-step review pipeline.
- Daily transaction and high-risk trends.
- A high-risk transaction queue with analyst actions.
- A fraud-spike notice when flagged volume rises above the window average.
- Held-out model metrics and threshold sensitivity.
- Global SHAP signal importance.
- A synthetic decision audit.
- Session-only payment capture, hold, and refund examples.

### Transaction explorer

Use this page to:

- Search by transaction, order, email, or contact.
- Filter by date, amount, status, payment method, currency, geography, and device state.
- Show only international payments.
- Upload a model-ready CSV.
- Run the model and inspect returned parameters, scores, statuses, and reasons.
- Download the filtered results.

Currency totals remain separate. For example, INR and USD are never added into one misleading total.

### Transaction investigation

This page focuses on one transaction. It shows:

- Transaction and customer details.
- Risk score and individual fraud signals.
- A reviewer-ready evidence report for high-priority transactions.
- Case status controls and analyst notes.
- Grounded chat that uses only the selected transaction's visible fields and evidence.

### Case management

This page lists cases created during investigation. Analysts can filter cases by status, priority, assignee, transaction ID, or customer and reopen the selected transaction for further review.

Case status and notes use the `fraud_cases` and `fraud_case_notes` Supabase tables. They are separate from Razorpay enforcement records, so marking a synthetic case does not affect a real payment.

## The Kaggle dataset

FraudX learns from **IEEE-CIS Fraud Detection**, a public Kaggle dataset of real, anonymized online payments provided by Vesta Corporation.

| Item | Value |
|---|---|
| Transactions | 590,540 |
| Labeled fraud | 20,663 (3.50%, about 1 in 29) |
| Period | About six months, roughly December 2017 to May 2018 |

Two files are used and joined on `TransactionID`:

- `train_transaction.csv` has one row per payment, including the `isFraud` label (1 = fraud, 0 = legitimate).
- `train_identity.csv` has device and browser details, available for only some payments.

### What the columns mean

| Columns | Meaning |
|---|---|
| `TransactionAmt`, `TransactionDT` | Amount, and time in seconds from an undisclosed start date |
| `ProductCD` | Product type code |
| `card1`-`card6`, `addr1`, `addr2` | Card attributes and billing area |
| `P_emaildomain`, `R_emaildomain` | Purchaser and recipient email domains |
| `C1`-`C14` | Counts |
| `D1`-`D15` | Time gaps |
| `M1`-`M9` | Match checks |
| `V1`-`V339` | Signals engineered by Vesta |
| `id_*`, `DeviceType`, `DeviceInfo` | Device and browser details |

Vesta does not disclose the exact meaning of each `C`, `D`, `M`, and `V` column. Together they account for about 59% of the model's signal importance.

### What we did with the data

1. **Joined and sorted.** The two files are merged and ordered by time. Payments without identity details are kept.
2. **Split by time.** The oldest 70% (413,378 payments) is for training. The newest 30% (177,162) is held out for testing.
3. **Built a pseudo-customer.** The data has no customer ID, so one is estimated from card attributes, billing area, and account start day.
4. **Created 42 signals.** Examples are payment velocity, unusual amount, rapid repeats, a new device or email, the customer's earlier averages, and how common a card is. History signals use only earlier payments.
5. **Reduced the `V` columns.** The 80 most useful of 339 are kept, chosen on training data only.
6. **Prepared the values.** Text columns become numeric codes learned from training data. Missing values stay missing, because XGBoost handles them directly.
7. **Tuned XGBoost.** 8 parameter combinations were compared on two later time windows inside the training period.
8. **Chose the review threshold.** 0.034 gave the fewest false alarms while still catching at least 79% of fraud on the most recent 20% of the training period.
9. **Retrained and tested.** The final model was trained on the full 70% and evaluated on the held-out 30%.

The sections below explain the main steps in simple terms. The example payments are made up.

#### Joining the two files

Both files use the same `TransactionID`, so the details of each payment can be placed in one row:

| TransactionID | Amount (payment file) | Card (payment file) | Device (identity file) | `isFraud` |
|---|---:|---|---|---:|
| 101 | $50 | Visa | Unknown | 0 |
| 102 | $900 | Mastercard | Mobile | 1 |

Payment 101 has no identity details. It is kept, and the device is left empty.

#### Cleaning the data

Cleaning means getting messy records into a shape the model can learn from, without inventing facts:

| Problem in the raw data | Example | What we do |
|---|---|---|
| Details split over two files | Device is in a separate file | Join them on `TransactionID` |
| Rows not guaranteed in time order | A March payment listed before a February one | Sort by time |
| Missing values | No device recorded | Leave them empty; never guess. "Missing" can itself be a clue |
| Text the model cannot calculate with | `visa`, `gmail.com` | Give each common value a number code |
| Very rare text values | An email domain seen 3 times | Treat as unknown (fewer than 20 uses), so the model does not memorize one-offs |
| Too many similar columns | 339 `V` columns | Keep the 80 most useful |

No payments are deleted, and unusual amounts are kept. A strange payment may be exactly the fraud we want to find.

#### Training, validation, and test split

```text
Oldest ----------------------------------------------> Newest
|    Learning 56%    |  Validation 14%  |    Test 30%    |
|       study        |  practice exam   |   final exam   |
```

| Part | Share | Payments | Purpose |
|---|---:|---:|---|
| Learning | 56% | 330,702 | Fit the candidate models |
| Validation | 14% | 82,676 | Help choose the model settings and set the 0.034 threshold |
| Test | 30% | 177,162 | Measure the final result |

Learning and validation together form the 70% training period. Once the settings and threshold were fixed, the model was retrained on that full 70%.

- **Why split by time?** A real system learns from past payments to judge future ones. A random split would mix the two and make results look better than they are.
- **Why have validation?** Choosing settings on the test data would be like seeing the exam paper early.
- **Why 30% for testing?** It covers about two months and 6,125 frauds, which is a stronger check over time than a smaller test. A 70/15/15 split is also valid, but it has not been trained or compared here.

#### Estimating the customer

The data has no customer name or ID. Payments are treated as one customer's when the card details, billing area, and account start day all match:

| Payment | Card | Billing area | Account start | Treated as |
|---|---|---|---|---|
| 1 | Visa 1234 | 315 | Day 10 | Customer A |
| 2 | Visa 1234 | 315 | Day 10 | Customer A |
| 3 | Visa 1234 | 420 | Day 55 | Customer B |

This is an estimate and will sometimes be wrong.

#### Creating the 42 signals

The signals help the model judge whether a payment is normal for that customer. For example, suppose Customer A usually spends about $50 and a $900 payment arrives:

| Question | Answer | Unusual? |
|---|---|---|
| Is the amount normal? | About 18 times the usual | Yes |
| Was there another payment moments ago? | Yes, 2 minutes ago | Yes |
| Has this device been used before? | No | Yes |
| Has this email domain been used before? | Yes | No |

| Group | Signals |
|---|---|
| Amount and time | `amount_log`, `amount_cents`, `hour_sin`, `hour_cos`, `weekday` |
| Email | `email_mismatch` |
| Card activity | `card_txn_count_1h`, `card_txn_count_24h` |
| Customer activity | `uid_txn_count_prior`, `uid_txn_count_24h`, `seconds_since_uid_last_txn`, `rapid_repeat` |
| Customer spending | `uid_amount_mean`, `uid_amount_std`, `uid_amount_zscore`, `amount_to_uid_mean_ratio` |
| New for this customer | `uid_new_email`, `uid_new_device`, `uid_new_product` |
| Customer's earlier averages (11) | `uid_C1_mean`, `uid_C13_mean`, `uid_D15_mean`, `uid_dist1_mean`, and similar |
| Account start days (5) | `D2_start_day`, `D4_start_day`, `D10_start_day`, `D11_start_day`, `D15_start_day` |
| How common a value is (7) | `card1_frequency`, `card1_addr1_frequency`, `DeviceInfo_frequency`, and similar |

The last three groups were added to reduce false alarms. They help the model recognize a payment that looks unusual in general but is normal for that customer or card. "How common" is counted from training payments only.

No single signal proves fraud. The model considers them together with the other inputs.

#### Using only the past

History signals use only payments made before the one being checked:

| Date | Customer A pays | Used when checking 10 March? |
|---|---:|---|
| 1 March | $50 | Yes |
| 5 March | $50 | Yes |
| **10 March** | **$900** | This is the payment being checked |
| 15 March | $1,000 | No, it has not happened yet |

#### What training means

Training is learning from past examples where the answer is already known:

1. Show the model a payment's details, but not the answer.
2. The model guesses how likely fraud is.
3. Compare the guess with the real label.
4. Adjust the model to make that mistake smaller.
5. Repeat over all the training payments.

The model is not given rules such as "block payments over $500". It finds the patterns itself. After training it stops learning: scoring a new payment uses what it learned but does not change the model.

#### What XGBoost does

XGBoost builds many small **decision trees**. Each tree is a short list of yes/no questions:

```text
Is the amount far above this customer's usual?
|-- No  --> lower the risk a little
`-- Yes --> Is the device new for this customer?
            |-- No  --> raise the risk a little
            `-- Yes --> raise the risk more
```

One tree is a weak judge. XGBoost adds trees one at a time, and **each new tree focuses on the mistakes left by the trees before it**. The final score combines all of them:

| Step | Fraud risk for one payment (made-up numbers) |
|---|---:|
| Starting guess | 3% |
| After tree 1: amount is unusual | 10% |
| After tree 2: device is new | 24% |
| After tree 3: email domain is familiar | 19% |
| ...after all trees | 21% |

The score is then compared with the review threshold. At or above it, the payment is flagged for a person to check.

We use XGBoost because it works well on table-shaped data, handles missing values without guessing, finds combinations of clues, and can be explained with SHAP. In our comparison it also ranked fraud better than logistic regression and random forest (see [Model summary](#model-summary)).

Two words that appear in the results:

- **Precision:** of the payments we flagged, how many were really fraud? Low precision means many false alarms.
- **Recall:** of all the real frauds, how many did we flag? Low recall means missed fraud.

Raising the threshold gives fewer false alarms but misses more fraud. Lowering it does the opposite.

#### Model inputs

The final model has 214 inputs:

| Input group | Count |
|---|---:|
| Transaction amount | 1 |
| Signals created by FraudX | 42 |
| Numeric IEEE-CIS columns (card, address, distance, `C`, `D`, `id_*`) | 60 |
| Selected `V` columns | 80 |
| Text columns converted to codes | 31 |

See [Model summary](#model-summary) for results and [Known limitations](#known-limitations) for what they do not show. The dashboard's 80 demo transactions are synthetic and do not come from this dataset.

## Model summary

The model is trained on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) training data: 590,540 real, anonymized e-commerce transactions with 20,663 labeled frauds (3.50%), joined to identity records where available. Vesta Corporation provided the data. It spans about six months (the dataset gives only a seconds offset, so dates are approximated from a 2017-11-30 reference).

The oldest 70% of transactions train the model. The newest 30% (177,162 transactions, about 2018-03-30 to 2018-05-31) are held out as the test window. They were never used to choose features, settings, or the threshold. Two model versions have now been evaluated on them: the first model and this one.

| Metric | Held-out result |
|---|---:|
| Model | Tuned, uncalibrated XGBoost |
| Decision threshold | 0.034 |
| Precision | 28.21% |
| Recall | 75.54% |
| F1 | 41.08% |
| False-positive rate | 6.88% |
| Share of transactions flagged | 9.26% |
| PR-AUC | 0.6037 |
| ROC-AUC | 0.9281 |
| Brier score | 0.0205 |

At this threshold:

| Outcome | Transactions |
|---|---:|
| True positives | 4,627 |
| False positives | 11,775 |
| True negatives | 159,262 |
| False negatives | 1,498 |

#### Fewer false alarms than the first model

| On the same held-out payments | First model | Current model |
|---|---:|---:|
| False alarms | 22,502 | 11,775 (48% fewer) |
| Frauds caught, out of 6,125 | 4,886 | 4,627 (259 fewer) |
| False alarms when both catch about 80% of fraud | 22,502 | 16,484 (27% fewer) |

The last row is the fair measure of how much better the model itself is. The rest of the drop comes from stricter flagging, which misses some more fraud. The threshold was set to keep recall at 79% on the validation window, but on the later test window it reached 75.5%, because behavior changes over time.

Compared with the other models on the same held-out window (descriptive only; this ranking did not select the saved model):

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| Tuned XGBoost (saved model) | 0.6037 | 0.9281 |
| Tuned XGBoost, calibrated | 0.5946 | 0.9277 |
| Random forest | 0.4671 | 0.8813 |
| Logistic regression | 0.2547 | 0.8446 |

### How to interpret these results

The review threshold follows one rule, applied on a validation window inside the training period: keep catching at least 79% of fraud (the first model's level there), then allow as few false alarms as possible. To change that balance, edit `MIN_RECALL` in `backend/src/evaluate.py` and retrain. The number 0.034 looks low, but most legitimate payments score far below it.

To compare options in money terms, the reports also assign an illustrative cost of `$5` to reviewing a legitimate payment and `$100` to missing a fraud. On that basis the total on the held-out window is $208,675, down from $236,410 for the first model. These costs are assumptions, not observed losses.

The cheapest threshold is sensitive to them. If a missed fraud cost `$500`, the cheapest rule on the held-out window would flag about 32% of all transactions (precision about 10%), a much larger review workload.

In practical terms, about 72 of every 100 transactions flagged at the saved threshold are false positives. This is why FraudX is designed for human review and not automatic payment blocking.

Performance is in the range reported for this public benchmark. It is a result on one dataset from one merchant ecosystem in 2017 to 2018. It is not a Razorpay business metric and does not prove production accuracy.

### Model features and training

IEEE-CIS has no customer, device or country identifiers, so FraudX builds a **pseudo-customer** from card attributes (`card1`-`card6`), billing zip (`addr1`) and an estimated account start day (`TransactionDT / 86400 - D1`). This is the common community heuristic. It will sometimes merge or split real customers, so the "customer profile" signals approximate behavior and do not verify identity.

History features use only transactions that happened before the row being scored. Transactions with the same timestamp cannot observe one another.

Signals include:

- Card and customer-profile transaction counts over one-hour and 24-hour windows.
- Deviation from the customer profile's earlier spending (z-score and ratio to its mean).
- Whether the email domain, device or product code is new for the customer profile.
- Purchaser vs recipient email-domain mismatch.
- Time since the profile's previous transaction, and rapid repeats within five minutes.
- Time of day and weekday.
- The customer profile's earlier averages of 11 Vesta columns.
- Calendar start days derived from five Vesta time gaps (`D2`, `D4`, `D10`, `D11`, `D15`).
- How common the card, billing area, email domain, device and browser were in the training window.
- Vesta's own masked columns, passed through unchanged: `C1`-`C14`, `D1`-`D15`, `M1`-`M9`, `id_*`, device type and info, and 80 of the 339 `V` columns. The 80 were chosen by gain on the training window only (`python -m backend.src.select_v_features`).

Vesta does not disclose what the masked columns mean, so explanations for those signals can only name the column and its value.

Training uses a chronological 70/30 split. XGBoost parameters are selected with expanding temporal validation folds (8 candidates in a range narrowed by earlier experiments on the same folds, because each fits on up to 330,000 rows), and the operating threshold is selected on a final validation window before one evaluation on the held-out test window.

The training search uses seed `20260903`.

To rebuild the model, evaluation files, and global importance artifact (after downloading the data as described in the quick start):

```bash
python -m backend.src.train
python -m backend.src.global_importance
```

Training takes roughly 15 minutes on a recent laptop. The saved model is written to `backend/models/fraud_detector.joblib`.

### Uploading your own data

The CSV tester expects the IEEE-CIS column format. Only these are required: an amount (`TransactionAmt`), `card1`, and a time (`TransactionDT` in seconds, or a `timestamp`). `TransactionID` is inferred if absent. Every other IEEE-CIS column present is used, and missing ones are treated as unknown, so accuracy falls the fewer of them a file contains. The tester disclaims which columns it used, inferred and ignored. Amounts are displayed as USD, since Vesta does not state a currency.

## Evidence reports and chat

For a flagged model-scored transaction, FraudX:

1. Finds the strongest positive SHAP contributors.
2. Converts those values into deterministic evidence, such as unusual velocity, geography mismatch, amount deviation, or a new device.
3. Optionally asks Azure OpenAI to summarize the supplied evidence in plain language.

SHAP explains model behavior; it is not proof that fraud occurred.

Azure OpenAI is optional. Without it, scoring and deterministic evidence still work.

To enable generated reports and chat, copy `.env.example` to `.env` and configure:

```dotenv
AZURE_OPENAI_API_KEY=replace-with-your-api-key
AZURE_OPENAI_ENDPOINT=https://your-resource-name.openai.azure.com
AZURE_OPENAI_DEPLOYMENT_NAME=your-chat-model-deployment
AZURE_OPENAI_API_VERSION=v1
```

Use the endpoint, deployment name, and API version shown in the Azure portal. Restart FastAPI after changing `.env`.

## Supabase storage

Supabase can store:

- Razorpay review records.
- Webhook event IDs for duplicate protection.
- Authorization revocations.
- The append-only enforcement audit.
- Uploaded datasets and model outputs.
- Analyst case statuses and notes.

The demo fixtures and trained model artifacts remain local. Uploaded IEEE-CIS rows are stored in the existing dataset tables, with the closest real fields mapped into their legacy columns (for example `merchant_category` holds `ProductCD`, and `ip_country` holds `unknown`).

### Setup

1. Run these migrations in the Supabase SQL Editor, in order:

   ```text
   supabase/migrations/20260904145002_supabase_review_storage.sql
   supabase/migrations/20260904171009_fraud_case_management.sql
   supabase/migrations/20260905042852_dataset_scoring_storage.sql
   supabase/migrations/20260905090000_dataset_score_parameters.sql
   ```

2. Add the server-only settings to `.env`:

   ```dotenv
   FRAUDLENS_STORAGE=supabase
   SUPABASE_URL=https://your-project-ref.supabase.co
   SUPABASE_SECRET_KEY=sb_secret_...
   ```

3. Start the API and verify the connection:

   ```bash
   curl http://localhost:8000/health/storage
   ```

A working connection returns:

```json
{"status":"ok","backend":"supabase"}
```

Keep `SUPABASE_SECRET_KEY` on the server. Do not expose it in frontend JavaScript, browser environment variables, or source control.

The default `FRAUDLENS_STORAGE=sqlite` mode remains available for isolated local testing and the mock walkthrough. Case management requires the Supabase case tables.

## Optional Razorpay Test Mode integration

Use this integration only for Razorpay Test Mode. The mock demo is the simplest and safest presentation path.

### Requirements

1. Create a Razorpay Partner application in Test Mode.
2. Approve the `read_write` OAuth scope in the Partner Dashboard.
3. Configure Orders API payments with Manual Capture.
4. Configure Test Mode webhooks for `payment.authorized` and `payment.captured`.
5. Keep all credentials server-side and outside Git.

### Environment variables

```dotenv
RAZORPAY_CLIENT_ID=replace-with-your-test-client-id
RAZORPAY_CLIENT_SECRET=replace-with-your-test-client-secret
RAZORPAY_REDIRECT_URI=http://localhost:8501
RAZORPAY_MODE=test
RAZORPAY_WEBHOOK_SECRET=replace-with-your-webhook-secret
RAZORPAY_ENFORCEMENT_DB=backend/data/razorpay_enforcement.sqlite3
RAZORPAY_MOCK_AUTH=false
RAZORPAY_AUTH_DISABLED=false
```

The OAuth redirect URI and scope approval must also be configured in the Razorpay Partner Dashboard.

### Review behavior

- The OAuth client secret and access token remain on the server.
- Webhook signatures are verified against the raw request body.
- Duplicate webhook event IDs are ignored.
- Capture and refund actions re-fetch the current payment before changing it.
- Repeated actions against an already captured or refunded payment become recorded no-ops.
- Refunds use a stable idempotency key.
- Every payment mutation requires an explicit human action.

An uncaptured authorization is not immediately cancelled by FraudX. Razorpay releases or refunds it according to the account's configured authorization timeout.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Check whether the API is running. |
| `GET` | `/health/storage` | Check the configured storage backend and schema. |
| `POST` | `/score` | Score one IEEE-CIS-format transaction. |
| `POST` | `/score/batch` | Score a chronological IEEE-CIS-format batch. |
| `POST` | `/datasets/score` | Score and optionally store an uploaded dataset. |
| `POST` | `/report/{transaction_id}` | Build evidence for a retained scored transaction. |
| `POST` | `/demo-report` | Build an evidence report for a dashboard demo transaction. |
| `POST` | `/chat/{transaction_id}` | Ask about a retained scored transaction. |
| `POST` | `/preview-chat` | Ask about fields visible in the dashboard. |
| `POST` | `/webhooks/razorpay` | Receive verified Razorpay Test Mode webhooks. |
| `GET` | `/cases` | List fraud-review cases. |
| `GET` | `/cases/{transaction_id}` | Read one case and its notes. |
| `POST` | `/cases/{transaction_id}/status` | Create or update a case status. |
| `POST` | `/cases/{transaction_id}/notes` | Add an analyst note to a case. |

Batch scoring returns reviewer-friendly fields such as `velocity`, `ip_billing`, `device`, `amount_deviation`, `hour`, `status`, and optional `actual` labels in addition to the engineered model fields. IEEE-CIS has no IP geolocation, so `ip_billing` reports `Not available`, and `device` reports `Unknown` unless `DeviceInfo` is supplied.

Uploaded datasets are isolated from one another while preserving chronological feature history within each dataset. Single-transaction scoring keeps recent history in API memory.

## Run the tests

Run the full suite from the repository root:

```bash
python -m pytest -q
```

Use `python -m pytest -v` to list every test by name.

### What the tests cover

The suite has 140 tests in 16 files.

| Area | File | Tests | What it checks |
|---|---|---:|---|
| Razorpay | `test_razorpay_enforcement.py` | 15 | Webhook signatures, duplicate events, exact-amount capture, no capture after confirmed fraud, no repeated capture or refund, and the audit log |
| Razorpay | `test_razorpay_oauth.py` | 6 | Connecting and disconnecting an account, fetching payments, and refusing live mode |
| Razorpay | `test_mock_enforcement.py` | 1 | The simulated payment actions have no real gateway or HTTP dependency |
| Model | `test_features.py` | 15 | Feature values, and that future transactions never influence earlier ones |
| Model | `test_evaluate.py` | 6 | Metrics, costs, and use of the threshold chosen on validation data |
| Model | `test_global_importance.py` | 5 | Signal grouping and importance percentages |
| Model | `test_production_explanations.py` | 4 | The saved model loads, and its reasons are readable and match its decisions |
| Uploads and reports | `test_report.py` | 12 | Reports and chat stay grounded in evidence and work without Azure OpenAI |
| Uploads and reports | `test_dataset_api.py` | 9 | Batch scoring, input validation, and behavior when storage is unavailable |
| Uploads and reports | `test_dataset_store.py` | 2 | Saving uploaded rows and their results |
| Cases and storage | `test_case_api.py` | 8 | API routes for case status and notes |
| Cases and storage | `test_case_store.py` | 7 | Case storage requests to Supabase |
| Cases and storage | `test_case_client.py` | 6 | The dashboard's calls to the case API |
| Cases and storage | `test_supabase_store.py` | 6 | Payment-review storage and the choice of SQLite or Supabase |
| Dashboard | `test_dashboard_processing.py` | 23 | CSV parsing, filters, cost calculations, and safe exports |
| Dashboard | `test_dashboard_ui.py` | 15 | Page loading, main interactions, and key layout rules |

`conftest.py` contains no tests. It gives each test a temporary SQLite database and blanks the Supabase credentials, so tests do not touch a real project.

### What the tests do not prove

- Razorpay, Supabase, and Azure OpenAI are replaced with fakes, so passing tests do not confirm that real credentials or services work.
- The tests check that the code behaves as expected. They do not measure model accuracy; see [Model summary](#model-summary) for that.

### Run part of the suite

Run only the dashboard tests:

```bash
python -m pytest -q tests/test_dashboard_ui.py
```

Run the mock-enforcement isolation checks:

```bash
python -m pytest -q tests/test_mock_enforcement.py \
  tests/test_dashboard_ui.py -k "mock_enforcement or fraud_confirmation or captured_edge_case"
```

These checks fail if a simulated capture or refund attempts an outbound payment request.

## Security boundaries

- `.env` is ignored by Git.
- OAuth tokens, API keys, Supabase secrets, and webhook secrets stay server-side.
- Supabase review tables deny public-role access through grants and row-level security.
- Razorpay webhooks require a valid HMAC signature.
- OAuth and enforcement reject live-mode use.
- Mock payment actions have no real enforcement or HTTP dependency.
- The model cannot trigger capture or refund.
- CSV exports are protected against spreadsheet-formula injection.
- Transaction context is treated as untrusted data when generating explanations.

Check that `.env` is not tracked:

```bash
git check-ignore -v .env
git ls-files .env
```

The second command should return no output.

## Project structure

```text
frontend/
  app.py                    Entry point: page setup, connection, navigation, routing
  views/                    One module per dashboard page, plus the CSV tester
  config.py                 Environment settings and artifact paths
  connection.py             Razorpay connection screen
  transactions.py           Demo, Razorpay, and scored-CSV transaction loading
  case_panels.py            Case status and notes panels shared by two pages
  ui.py                     Branding, shared labels, and small helpers
  redesign.css              Dashboard styling
  processing.py             Filtering, reports, and API adapters
  mock_enforcement.py       Session-only payment actions
  razorpay_oauth.py         Test Mode OAuth and payment client

backend/
  api/main.py               FastAPI routes
  data/ieee/                IEEE-CIS Kaggle files (downloaded, git-ignored)
  src/ieee_data.py          IEEE-CIS loader and join
  src/select_v_features.py  Training-window V-column selection
  models/                   Saved trained model
  reports/                  Metrics and evaluation charts
  src/features.py           Pseudo-customer, point-in-time feature engineering
  src/train.py              Model training and selection
  src/score.py              Single and batch scoring
  src/explain.py            SHAP evidence and reason codes
  src/review_store.py       SQLite and Supabase storage adapters
  src/razorpay_enforcement.py
                             Webhook, audit, capture, and refund logic

supabase/migrations/         Supabase schema and security policies
tests/                       Unit, integration, security, and UI tests
```

For separate deployments, install `frontend/requirements.txt` in the Streamlit service and `backend/requirements.txt` in the FastAPI service. The root `requirements.txt` contains both plus local test dependencies.

## Known limitations

- Reported metrics come from one public dataset (IEEE-CIS, 2017 to 2018, one merchant ecosystem). They do not measure performance on Razorpay traffic.
- IEEE-CIS has no customer or device identifier, so the "customer profile" is a heuristic built from card attributes, billing zip and an estimated account start day.
- Vesta masks the meaning of the `C`, `D`, `M`, `V` and most `id_*` columns, so explanations for those signals can only name the column and its value.
- There is no IP geolocation in the data, so no billing-vs-IP country signal is available.
- The dashboard's 80 demo transactions are still synthetic UI fixtures.
- The $5 / $100 review costs are illustrative assumptions.
- About 7 in 10 flagged payments are still false alarms, and about 1 in 4 frauds is missed on the held-out window.
- Start-day signals depend on the calendar, so scores for payments dated far outside the dataset's 2017 to 2018 period are less reliable. The model needs regular retraining.
- Real Razorpay payment rows are not model-scored without additional enrichment data.
- There is no production webhook pipeline for real-time model scoring.
- Test Mode capture and refund actions require a human click.
- Fulfillment status is local; no warehouse or order-management system is connected.
- Supabase migrations must be applied before durable review and dataset storage can work.
- OAuth state, mock state, and online scoring history are process-local.
- API restarts clear in-memory scoring history.
- Real disputes and chargebacks are not used for retraining.
- Production use would require privacy controls, calibration review, drift and fairness monitoring, operational approval, and shared resilient infrastructure.

## Design principles

1. **Evidence before automation** — Every score should have inspectable reasons.
2. **Humans control money movement** — No model-driven capture or refund.
3. **Clear data boundaries** — The model's dataset, the demo fixtures and Razorpay data stay separate.
4. **Time-aware evaluation** — Future transactions never influence earlier features.
5. **Visible trade-offs** — False positives and costs are reported honestly.

## Acknowledgements

The reporting structure was informed by the public [Financial Fraud Risk Engine](https://github.com/AmirhosseinHonardoust/Financial-Fraud-Risk-Engine), and the model comparison was inspired by [FraudGuard-ML](https://github.com/Arindam-GitH/FraudGuard-ML).

FraudX trains on the public [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset provided by Vesta Corporation through Kaggle, subject to the competition's terms. The chronological feature pipeline, training process, scoring logic, enforcement code, and dashboard implementation are its own.
