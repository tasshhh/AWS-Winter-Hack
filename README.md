# transitQ

**Your train is 30 minutes late. Will you still make the 18:15 from Kanpur?**

[Open transitQ](https://preview.dk120pxjdv85j.amplifyapp.com/) · [Try it locally](#try-it-locally) · [Held-out results](#how-well-did-it-work) · [AWS](#how-the-aws-application-works) · [Repository guide](#repository-guide) · [AI disclosure](#how-we-used-ai)

transitQ predicts when an Indian Railways passenger will reach their stop and estimates the chance of arriving too late for what comes next. You choose the commitment and how much time you need to get there.

Winter fog across North India can disrupt a journey long before a passenger reaches their stop. We built transitQ for **WeMakeDevs × AWS Winter Hacks**, inspired by the organizers’ [Fog Mode idea](https://www.wemakedevs.org/aws/winter). We extended the idea to personal commitments, so you can also check whether you’ll reach an exam, appointment or pickup on time.

## A change of trains at Kanpur

In this [mocked browser test](frontend/integration/h6-acceptance.spec.js), all times are IST. Train **12004** last reported at Ghaziabad, 30 minutes late. It’s due at Kanpur Central at **16:45**. If the delay stays the same, you’ll arrive at **17:15**. The historical model expects a further 15 minutes of delay.

| What you see | What it means |
| --- | --- |
| **17:30** predicted arrival | You have 45 minutes until the onward train leaves at 18:15. |
| **18:00** latest safe arrival | You’ve reserved 15 minutes to change platforms. That leaves 30 minutes of slack. |
| **17:04–18:06** historical 80% range | The range extends beyond your cutoff, even though the predicted arrival is comfortably inside it. |
| **13%** estimated risk · Early warning | In this mocked journey the app shows a 13% chance of arriving after 18:00, assuming the onward departure time stays fixed. |

This mocked example is separate from the held-out and validation figures below. An arrival after 18:00 puts your transfer at risk; it doesn't establish that you missed the train.

**Same train, different decision.** If you have an 18:15 appointment and need 30 minutes to get there, your cutoff moves to **17:45**. Increasing the buffer moves the cutoff earlier and can raise the estimated risk. Changing the priority only changes when transitQ warns you.

## Try it locally

With Node.js 24 installed, run these commands from the repository root.

```sh
cd frontend
npm ci
npm run dev
```

1. Open the URL Vite prints. Choose **12004**, board at **New Delhi (NDLS)** and get off at **Kanpur Central (CNB)**. Select a boarding date.
2. Add a personal commitment shortly after the scheduled arrival. Enter a 15-minute travel buffer and start tracking.
3. Reload the tab to resume. Try the same trip again with a 30-minute buffer and compare the latest safe arrival times.

For a train recovering lost time, try **12003**. For an overnight journey, try **12230**.

The default demo replays seven sample trains without AWS credentials or provider keys. It simulates arrival errors, so the percentage may differ from the example above. The [local API walkthrough](backend/README.md) runs a separate fixture service. [Frontend settings](frontend/README.md) explain how to connect it.

## Where the numbers come from

**Destination arrival (H4)** starts with the last observed delay. It uses historical runs to estimate how much delay the train might gain or recover before your stop. Where a model estimate is unavailable, the app can show a labelled estimate that carries the current delay forward.

**Deadline risk (H6)** groups past prediction errors by scheduled travel time remaining. It uses the middle 80% of those errors to form an arrival range. To estimate risk, it counts how often the error exceeded the time between the predicted arrival and your cutoff.

**Weather and prediction timing.** We couldn’t establish that the historical weather data would have been available when each prediction was made. Using it could have given the model information from the future. Weather shown for stops ahead is separate from H4.

## How well did it work?

The [winter dataset](V2.2/Release/README.md) contains **6,306,552 usable prediction pairs across 64,755 journeys**: `3,108,366` training pairs (`32,033` journeys, December 2025), `1,518,787` validation pairs (`15,702` journeys, January 1–15, 2026), and `1,679,399` held-out test pairs (`17,020` journeys, January 16–February 3, 2026 IST), excluding `79,978` boundary-quarantined pairs. The study focused on Northern Railway, North Central Railway and Delhi NCR. Each prediction pairs an observation with a downstream destination. A single journey can contribute many pairs, so we kept whole journeys together when splitting by date.

We investigated historical shrinkage models (`H1`–`H4`), railway-only CatBoost (`G1`–`G5`), ensembles (`H4 + G1 + G4`) and weather-based lookup experiments (`H5-A`, `H5-B`), and selected `H4_s1_k10` for serving. See the [model guide](models/README.md) and [research history](docs/research-history.md) for the studies and their limitations.

On **17,020 later train journeys**, transitQ reduced mean absolute arrival error by **26.66%** versus assuming the current delay would stay the same. We evaluated the frozen models on 1,679,399 observation–destination pairs across 1,689 trains from January 16 to February 3, 2026 (IST).

| What we measured | Held-out result (Jan 16–Feb 3, 2026 IST) |
| --- | --- |
| Mean absolute arrival error (pair-weighted) | **26.86 → 19.70 minutes**. The estimated reduction was 7.16 minutes (95% journey-clustered interval 6.73–7.59; relative reduction **26.66%**, 25.43–27.86%). |
| Mean absolute arrival error (each journey weighted equally) | **20.08 → 15.56 minutes** |
| Predictions within 15 minutes of arrival | **52.19% → 61.71%** |
| Arrivals inside H6’s nominal 80% range | **79.25%**, with an average range width of 61.50 minutes |
| Arrival more than 30 minutes after the predicted ETA | **10.81%** estimated risk and **11.08%** observed frequency (**−0.27** percentage-point gap) |

**Long trips remain harder.** With at least eight scheduled hours left (`221,166` held-out pairs), H4 reduced mean absolute error from 60.70 to **48.13 minutes** (vs. 4.70 minutes under 30 minutes remaining), and at the 30-minute margin H6 estimated 23.34% risk against 25.73% observed (**−2.39** percentage points). That large remaining error is why transitQ shows an arrival range alongside the point estimate and lets passengers check refreshed station reports; comparing shorter and longer horizon groups does not establish that refreshing the same journey improves accuracy or prevents missed connections.

**Deadline-risk calibration differs across splits.** On the held-out test, H6 U1 underestimated late-arrival risk at five of the six pooled margins (`0`, `15`, `30`, `45`, and `60` minutes), slightly overestimated at `90` minutes (`+0.06` percentage points), underestimated at every tested margin for segments of eight hours or more, and obtained lower overall Brier scores than the fixed Gaussian baseline U0 at all six margins. In the earlier January 8–15 validation study (`798,640` pairs, calibrated on January 1–7, overlapping January 1–15 H4 selection), H6 underestimated risk at all six pooled margins (`10.49%` vs. `13.07%` at 30 minutes) and had a worse Brier score than U0 at zero slack. Both studies measure late arrivals against hypothetical fixed deadlines; actual connections also depend on the onward departure and transfer time.

[Full test results and aggregate checks](docs/evaluation/v2.2/README.md) · [Earlier H4 selection](models/historical/results/validation_report.md) · [H6 calibration](models/uncertainty/results/uncertainty_report.md) · [Data splits](V2.2/Release/review/splits.csv)

## How the AWS application works

1. **AWS Amplify** hosts the React interface. **API Gateway** routes journey requests to FastAPI on **AWS Lambda**.
2. The API Lambda can fetch train progress from RailRadar, run H4 from a read-only SQLite file and use H6 when its error distributions are available.
3. **DynamoDB** stores tracking sessions, cached responses and provider usage counters. Sharing recent results reduces repeated calls for the same train.
4. When enabled, **EventBridge** invokes a monitoring Lambda every ten minutes. The public deployment template leaves this schedule off by default. Warnings appear in the app.

**Availability.** The active service configuration determines which estimates are available. Finding a train in the timetable doesn’t guarantee a current observation or a model prediction for your stop.

**Public defaults.** The [AWS template](backend/infra/app.yaml) starts in fixture mode with H6 and scheduled monitoring disabled. The hosted app can use different settings. Internal names such as `Fog Mode API`, `FOG_*` and `fog-mode.*` remain for compatibility with deployments and saved journeys.

**Model packaging.** We packaged H4 as a 22.67 MiB read-only SQLite file. The [SQLite comparison](experiments/h4_sqlite_equivalence/outputs/equivalence_report.md) found zero differences between the Lambda model and the reference predictions across all 1,518,787 validation pairs. This checks that packaging preserved the predictions. The held-out results above measure how close those predictions were to actual arrivals.

## Repository guide

| To check | Start here |
| --- | --- |
| Passenger flow and browser tests | [Frontend](frontend/README.md) · [Connection warning example](frontend/integration/h6-acceptance.spec.js) |
| API and session tracking | [Backend](backend/README.md) · [Integration contract](backend/docs/FRONTEND_INTEGRATION.md) |
| AWS deployment | [Deployment guide](backend/infra/DEPLOY.md) · [Model packaging](backend/docs/MODEL_DEPLOYMENT_HANDOFF.md) |
| Model selection and data sources | [Models](models/README.md) · [Data and reproduction](docs/data.md) · [Research history](docs/research-history.md) |
| Offline checks and required assets | [Testing guide](docs/testing.md) |

## How we used AI

Our team led the product design, research direction and experimental design. We set the acceptance criteria, interpreted the results and decided which changes to ship.

We used **Astra, GitHub Copilot, Claude and Gemini** under close supervision for research, coding, debugging, testing, technical reviews and documentation. Agents generated substantial portions of the implementation and helped draft this README. Component-specific credits (including OpenAI ChatGPT/Codex in the [frontend guide](frontend/README.md#credits)) are recorded in their respective guides.

We gave agents detailed instructions and asked for revisions when their work failed checks or relied on questionable assumptions. For example, we specified how to distinguish passenger stops from stations a train passes through and challenged whether historical weather data could have been available at prediction time. We also ran checks and tested the deployed passenger flow.

The arrival and risk estimates come from statistical models and historical errors. A language model does not generate the passenger’s forecast.

## Data and credits

Historical runs come from the [Indian Railways Runs dataset](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs). Timetable checks used [Indian Railways GTFS and NTES material](https://github.com/Neo2308/indianrailways-gtfs). Weather research used Open-Meteo and ECMWF/Copernicus ERA5. The integrated app uses RailRadar for railway updates and OpenWeather for weather information when configured.

The public checkout contains the demo, application code, methods and aggregate results. Full research reruns require separately stored inputs. Model-backed serving also requires verified model files.

[Photo credits](frontend/PHOTOS.md) · [Font license](frontend/FONT-LICENSE.txt)
