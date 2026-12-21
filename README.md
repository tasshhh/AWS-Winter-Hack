# transitQ

**Your train is 30 minutes late. Will you still make the 18:15 from Kanpur?**

[Open transitQ](https://preview.dk120pxjdv85j.amplifyapp.com/) · [Local setup](#try-it-locally) · [Held-out results](#how-well-did-it-work) · [AWS architecture](#how-the-aws-application-works) · [Repository guide](#repository-guide) · [AI disclosure](#how-we-used-ai)
<!-- Add the submitted YouTube URL between the parentheses, then remove the comment markers.
[Watch the demo]()
-->

transitQ predicts when your train will reach your stop and estimates whether you’ll have enough time for a connection, exam, appointment or pickup. You set the deadline and the time you need to get there.

Across **17,020 held-out winter journeys**, transitQ reduced mean absolute arrival error by **26.66%**, from 26.86 to 19.70 minutes per prediction.

We built transitQ for **WeMakeDevs × AWS Winter Hacks**, inspired by the organizers’ [Fog Mode idea](https://www.wemakedevs.org/aws/winter). Winter fog across North India can disrupt a journey long before a passenger reaches their stop.

## A change of trains at Kanpur

Train **12004** last reported at Ghaziabad, 30 minutes late. It’s due at Kanpur Central at **16:45**. Carrying that delay forward gives **17:15**. The historical model expects a further 15 minutes of delay.

![transitQ showing a 17:30 arrival at Kanpur, a 17:04–18:06 historical range and a 13% connection risk](docs/images/tracking.png)

*The actual frontend displaying [mocked browser-test data](frontend/integration/h6-acceptance.spec.js). All times are IST.*

| What you see | What it means |
| --- | --- |
| **17:30** predicted arrival | You have 45 minutes until the onward train leaves at 18:15. |
| **18:00** latest safe arrival | You’ve reserved 15 minutes to change platforms. That leaves 30 minutes of slack. |
| **17:04–18:06** historical 80% range | The range extends beyond your cutoff, even though the predicted arrival is comfortably inside it. |
| **13%** estimated risk · Early warning | The app estimates a 13% chance of arriving after 18:00 in this example. |

This estimate assumes the onward train leaves at the time you entered. An arrival after 18:00 puts your transfer at risk. It doesn't establish that you missed the train.

**Same train, different decision.** If you have an 18:15 appointment and need 30 minutes to get there, your cutoff moves to **17:45**. Increasing the buffer moves the cutoff earlier and can raise the estimated risk. Changing the priority only changes when transitQ warns you.

## Try it locally

For instant access, [open the hosted app](https://preview.dk120pxjdv85j.amplifyapp.com/). To run the app on your computer, follow the steps below.

The **standalone demo** runs seven simulated trains in your browser. You need Git, Node.js 24 with npm and internet access for installation. No AWS credentials, API keys or backend are required.

If you already have the repository, open a terminal in its root and skip the clone step. Otherwise, start here.

```sh
git clone https://github.com/tasshhh/AWS-Winter-Hack.git
cd AWS-Winter-Hack
```

**Windows PowerShell**

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev
```

**macOS or Linux**

```sh
cd frontend
npm ci
npm run dev
```

Keep the terminal running and open the **Local** URL printed by Vite, usually [http://localhost:5173](http://localhost:5173). If Vite selects another port, use the URL it prints. Press Ctrl+C to stop the server.

### Try a journey

1. Click **Try sample** to fill in train 12004 from New Delhi (NDLS) to Kanpur Central (CNB).
2. Choose **Personal commitment**. Keep the same date, set the time to **16:00 IST** and enter **15** minutes for travel.
3. Click **Predict arrival**. The sample shows a **15:35** prediction and a **15:45** latest safe arrival. Reload the page to resume the journey.
4. Select **New search** and repeat with a 30-minute buffer. Confirm replacement of the previous journey if prompted. The cutoff moves to **15:30**.

![Standalone demo with train 12004 selected and a personal commitment in Kanpur](docs/images/journey.png)

The standalone timetable schedules train 12004 at Kanpur at **14:00**. The browser test above uses **16:45** and a mocked H6 response. The standalone demo simulates arrival errors, so its times and risk percentage will differ. Try **12003** for a train recovering lost time or **12230** for an overnight journey.

<details>
<summary>Offline use and troubleshooting</summary>

- **Open without a server.** After installing dependencies, run `npm run build` (PowerShell users can run `npm.cmd run build`) in `frontend`. Open the generated `frontend/dist/index.html`. The source file `frontend/index.html` needs Vite.
- **Missing package.json.** Check that your terminal is in the repository’s `frontend` directory. Downloading only the README won’t install the app.
- **PowerShell blocks npm.ps1.** Use the `npm.cmd` commands above.
- **The app asks for an API.** Check your Vite environment overrides. The standalone demo uses `VITE_JOURNEY_MODE=standalone`. Restart Vite after changing it.

For a separate fixture API, follow the [backend walkthrough](backend/README.md) and [frontend settings](frontend/README.md).

</details>

## Where the numbers come from

**Destination arrival (H4)** starts with the last observed delay. It uses historical runs to estimate how much delay the train might gain or recover before your stop. Where a model estimate is unavailable, the app can show a labelled estimate that carries the current delay forward.

**Deadline risk (H6)** groups past prediction errors by scheduled travel time remaining. It uses the middle 80% of those errors to form an arrival range. To estimate risk, it counts how often the error exceeded the time between the predicted arrival and your cutoff.

**Weather and prediction timing.** We couldn’t establish that the historical weather data would have been available when each prediction was made. Using it could have given the model information from the future. Weather shown for stops ahead is separate from H4.

## How well did it work?

The [winter dataset](V2.2/Release/README.md) contains **6,306,552 usable prediction pairs across 64,755 journeys**: `3,108,366` training pairs (`32,033` journeys, December 2025), `1,518,787` validation pairs (`15,702` journeys, January 1–15, 2026), and `1,679,399` held-out test pairs (`17,020` journeys, January 16–February 3, 2026 IST), excluding `79,978` boundary-quarantined pairs. The study focused on Northern Railway, North Central Railway and Delhi NCR. Each prediction pairs an observation with a downstream destination. A single journey can contribute many pairs, so we kept whole journeys together when splitting by date.

We investigated historical shrinkage models (`H1`–`H4`), railway-only CatBoost (`G1`–`G5`), ensembles (`H4 + G1 + G4`) and weather-based lookup experiments (`H5-A`, `H5-B`), and selected `H4_s1_k10` for serving. See the [model guide](models/README.md) and [research history](docs/research-history.md) for the studies and their limitations.

We compared the frozen models with a baseline that carries the latest delay forward. The held-out evaluation covered 1,689 trains.

| What we measured | Held-out result |
| --- | --- |
| Mean absolute arrival error per prediction | **26.86 → 19.70 minutes**. The estimated reduction was 7.16 minutes (95% journey-clustered interval 6.73–7.59). |
| Mean absolute arrival error with each journey weighted equally | **20.08 → 15.56 minutes** |
| Predictions within 15 minutes of arrival | **52.19% → 61.71%** |
| Arrivals inside H6’s nominal 80% range | **79.25%**, with an average range width of 61.50 minutes |
| Arrival more than 30 minutes after the predicted ETA | **10.81%** estimated risk and **11.08%** observed frequency |

**Long trips remain harder.** With at least eight scheduled hours left, H4 reduced mean absolute error from 60.70 to 48.13 minutes. That remaining uncertainty is why the app shows a range and lets you check fresh station reports. Comparing horizon groups alone cannot tell us how much a refresh helps on a particular journey. At the same 30-minute margin, H6 estimated 23.34% risk and 25.73% of arrivals exceeded the cutoff. These figures measure late arrivals against hypothetical deadlines. Actual connections also depend on the onward departure and transfer time.

**Calibration.** H6 underestimated risk at five of the six pooled test margins and slightly overestimated it at 90 minutes. It underestimated risk at all six margins for journeys with at least eight hours left. H6 beat the fixed Gaussian baseline on Brier score at all six pooled test margins. In the earlier validation study, H6 underestimated risk at all six margins and had a worse Brier score at zero slack. H4 selection overlapped that validation window. The held-out results above come from a later period.

[Full test results and aggregate checks](docs/evaluation/v2.2/README.md) · [Earlier H4 selection](models/historical/results/validation_report.md) · [H6 calibration](models/uncertainty/results/uncertainty_report.md) · [Data splits](V2.2/Release/review/splits.csv)

## How the AWS application works

```mermaid
flowchart TD
    A["AWS Amplify Hosting"] -->|Serves React app| B["Passenger browser"]
    B -->|Journey requests| C["Amazon API Gateway"]
    C --> D["API Lambda · FastAPI"]
    E["Amazon EventBridge"] -->|Every 10 min when enabled| F["Monitoring Lambda"]
    D --> G["DynamoDB"]
    F --> G
    D --> H["RailRadar and OpenWeather"]
    F --> H
```

The API Lambda fetches train progress when configured, runs H4 from a read-only SQLite file for eligible stops and uses H6 when its error distributions are available. Weather for upcoming stations is displayed separately.

DynamoDB stores tracking sessions, cached responses and provider usage counters. When scheduled monitoring is enabled, the monitoring Lambda reassesses active journeys. Passengers see warnings in the app.

**Availability.** The active service configuration determines which estimates are available. Finding a train in the timetable doesn’t guarantee a current observation or a model prediction for your stop.

**Public defaults.** The [AWS template](backend/infra/app.yaml) starts in fixture mode with H6 and scheduled monitoring disabled. The hosted app can use different settings. Internal names such as `Fog Mode API`, `FOG_*` and `fog-mode.*` remain for compatibility with deployments and saved journeys.

**Model packaging.** We packaged H4 as a 22.67 MiB read-only SQLite file. The [SQLite comparison](experiments/h4_sqlite_equivalence/outputs/equivalence_report.md) found zero differences between the Lambda model and the reference predictions across all 1,518,787 validation pairs. This checks that packaging preserved the predictions. The held-out results above measure how close those predictions were to actual arrivals.

## Repository guide

| To check | Start here |
| --- | --- |
| Passenger flow and browser tests | [Frontend](frontend/README.md) · [Connection warning example](frontend/integration/h6-acceptance.spec.js) |
| API and session tracking | [Backend](backend/README.md) · [Integration contract](backend/docs/FRONTEND_INTEGRATION.md) |
| AWS deployment | [Deployment guide](backend/infra/DEPLOY.md) · [Model packaging](backend/docs/MODEL_DEPLOYMENT_HANDOFF.md) |
| Model selection and data sources | [Models](models/README.md) · [Data and reproduction](docs/data.md) |
| Offline checks and required assets | [Testing guide](docs/testing.md) |

## How we used AI

Our team led the product design, research direction and experimental design. We set the acceptance criteria, interpreted the results and decided which changes to ship.

We used **Astra, GitHub Copilot, Claude and Gemini** under close supervision for research, coding, debugging, testing, technical reviews and documentation. Agents generated substantial portions of the implementation and helped draft this README.

We gave agents detailed instructions and asked for revisions when their work failed checks or relied on questionable assumptions. For example, we specified how to distinguish passenger stops from stations a train passes through and challenged whether historical weather data could have been available at prediction time. We also ran checks and tested the deployed passenger flow.

The arrival and risk estimates come from statistical models and historical errors. A language model does not generate the passenger’s forecast.

## Data and credits

Historical runs come from the [Indian Railways Runs dataset](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs). Timetable checks used [Indian Railways GTFS and NTES material](https://github.com/Neo2308/indianrailways-gtfs). Weather research used Open-Meteo and ECMWF/Copernicus ERA5. The integrated app uses RailRadar for railway updates and OpenWeather for weather information when configured.

The public checkout contains the demo, application code, methods and aggregate results. Full research reruns require separately stored inputs. Model-backed serving also requires verified model files.

[Photo credits](frontend/PHOTOS.md) · [Font license](frontend/FONT-LICENSE.txt)
