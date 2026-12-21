# transitQ

**Have you ever had hell rain down on you because IRCTC told you that your train is on time but it ended up being hours late, and your angry dad had to wait in that cold early morning winter (and obviously it was blamed on you, duhhh) ? Well it happened with us, and that was sort of a motivator towards this project,**

[Open transitQ](https://preview.dk120pxjdv85j.amplifyapp.com/) · [Local setup](#try-it-locally) · [Held-out results](#how-well-did-it-work) · [AWS architecture](#how-the-aws-application-works) · [Repository guide](#repository-guide) · [AI disclosure](#how-we-used-ai)
<!-- Add the submitted YouTube URL between the parentheses, then remove the comment markers.
[Watch the demo]()
-->

transitQ predicts when your train will reach your stop and estimates whether you’ll have enough time for a connection, exam, appointment or pickup. You set the deadline and the time you need to get there.

Across **17,020 held-out winter journeys**, transitQ reduced mean absolute arrival error by **26.66%**, compared to a baseline delay carry-forward model. 

We built transitQ for **WeMakeDevs × AWS Winter Hacks**, inspired by the organizers’ [Fog Mode idea](https://www.wemakedevs.org/aws/winter). Winter fog across North India can disrupt a journey long before a passenger reaches their stop.

## Dad waiting at Kanpur 

Your train last reported at Ghaziabad, 30 minutes late. It’s due at Kanpur Central at **5:45 am**. Carrying that delay forward gives **6:15 am**. Last time you trusted your app's carry forward estimate and faced your dad's wrath. This time transitQ is here to save you.
Our model trained on historical delay data expects a further 45 minutes of delay.
<img width="1600" height="900" alt="dont ask me please im tired" src="https://github.com/user-attachments/assets/0e5e4f21-cee1-4d52-8660-2a47976a8518" />

##### *The numbers are different from the example because we want to distract you from our blatant laziness :big_smile: :rose:)*

| What you see                           | What it means                                                                                           |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| **7:00** predicted arrival             | You have 15 minutes until your dad leaves you stranded at the station                                   |
| **7:10** latest safe arrival           | You’ve reserved 5 minutes to walk out of the station. That leaves 10 minutes of slack.                  |
| **6:54–7:16** historical 80% range     | 80% of the trains that were historically 30 minutes late at Ghaziabad, arrived at Kanpur in this window |
| **13%** estimated risk · Early warning | The app estimates a 13% chance of arriving after **7:15** in this example.                              |

If it took you 10 minutes to walk outside the station instead of 5, you would be at a higher risk. Increasing the buffer moves the cutoff earlier and can raise the estimated risk. Changing the priority only changes when transitQ warns you.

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

The standalone timetable schedules train 12004 at Kanpur at **14:00**. The browser test above uses **16:45** and a mocked H6 response. The standalone demo simulates arrival errors, so its times and risk percentage will differ. Try **12003** for a train recovering lost time or **12230** for an overnight journey.


## Where the numbers come from

transitQ answers two questions in sequence. **When will I arrive?** And **what are the chances that I arrive too late?**

# Meet H4 and H6!!!!!
###### *{If you're wondering why they are weirdly named H4 and H6, that is because that is the number of tries it took for us to get the damn model to work :sob: H4's government name is actually H4_s1_k10, it was horror to get this to work in 24 hours}*


### Destination arrival prediction (H4)
###### *(It doesn't like to be called Hierarchical Shrinkage Model)*

A train running 30 minutes late at Ghaziabad may recover some of that delay before Kanpur or accumulate even more. Carrying the current delay forward assumes neither will happen.

H4 learns how delays evolve over a journey using **3.1 million historical prediction pairs**. It estimates how much delay a train is likely to gain or recover between its last reported station and the passenger's destination.

```mermaid
flowchart TD
    A["Latest station report<br/>Ghaziabad · 30 min late"]
    B["Historical railway data<br/>3.1 million training pairs"]
    C["Identify comparable journeys"]
    D["Estimated change in delay<br/>+15 minutes"]
    E["Predicted destination delay<br/>30 + 15 = 45 minutes"]
    F["Scheduled arrival<br/>16:45"]
    G["Predicted arrival<br/>17:30"]

    A --> C
    B --> C
    C --> D
    D --> E
    A --> E
    E --> G
    F --> G

    style A fill:#1e3a5f,color:#fff,stroke:#60a5fa
    style B fill:#1e3a5f,color:#fff,stroke:#60a5fa
    style D fill:#713f12,color:#fff,stroke:#fbbf24
    style G fill:#065f46,color:#fff,stroke:#34d399
```

#### How does H4 identify comparable journeys?

An exact historical match may have too few observations to produce a reliable estimate. H4 addresses this through **hierarchical shrinkage**, combining broad historical patterns with increasingly specific observations across five levels.

```mermaid
flowchart TD
    A["L5 · General patterns<br/>Remaining duration and current delay"]
    B["L4 · Train category<br/>Train type, remaining duration and current delay"]
    C["L3 · Route patterns<br/>Station pair and current delay"]
    D["L2 · Train-specific patterns<br/>Train number and station pair"]
    E["L1 · Most specific match<br/>Train number, station pair and current delay"]
    F["Final estimated change in delay"]

    A --> B --> C --> D --> E --> F

    style A fill:#172554,color:#fff,stroke:#60a5fa
    style B fill:#1e3a8a,color:#fff,stroke:#60a5fa
    style C fill:#1e40af,color:#fff,stroke:#60a5fa
    style D fill:#1d4ed8,color:#fff,stroke:#60a5fa
    style E fill:#2563eb,color:#fff,stroke:#93c5fd
    style F fill:#065f46,color:#fff,stroke:#34d399
```

At each level, H4 combines the median historical change in delay with the estimate from the preceding level. Groups supported by more historical journeys receive greater weight, while sparse groups rely more heavily on broader patterns. This reduces the influence of unusually early or late journeys.

$$
\text{Predicted delay} = \text{Current delay} + \text{Estimated change in delay}
$$

$$
\text{Predicted arrival} = \text{Scheduled arrival} + \text{Predicted delay}
$$

For the Kanpur example above:

| Component | Value |
|---|---:|
| Scheduled arrival | 16:45 |
| Current delay | +30 min |
| Estimated additional delay | +15 min |
| Carry-forward arrival | 17:15 |
| **H4 predicted arrival** | **17:30** |

When H4 is unavailable, transitQ can display a clearly labelled carry-forward estimate.

### Deadline risk prediction (H6)
##### *{She was born like an hour ago so she hasn't been named yet :sob:}*
Knowing that your train is expected to arrive at 17:30 is useful. Knowing how often similar predictions have been wrong by more than 30 minutes helps you decide whether to make alternative arrangements.

H6 learns from the historical prediction errors of H4.

$$
\text{Prediction error} = \text{Actual arrival} - \text{Predicted arrival}
$$

A positive error means the train arrived later than predicted. A negative error means it arrived earlier.

H6 groups these errors by remaining scheduled travel time, accounting for the greater uncertainty associated with predictions made further in advance.

```mermaid
flowchart TD
    A["Historical H4 predictions"]
    B["Actual recorded arrivals"]
    C["Calculate prediction errors"]
    D["Group errors by remaining scheduled travel time"]
    E["Historical error distribution"]
    F["10th and 90th percentiles"]
    G["Fraction of errors exceeding available slack"]
    H["80% arrival range<br/>17:04 – 18:06"]
    I["Estimated deadline risk<br/>13%"]

    A --> C
    B --> C
    C --> D --> E
    E --> F --> H
    E --> G --> I

    style A fill:#1e3a5f,color:#fff,stroke:#60a5fa
    style B fill:#1e3a5f,color:#fff,stroke:#60a5fa
    style E fill:#4c1d95,color:#fff,stroke:#a78bfa
    style H fill:#065f46,color:#fff,stroke:#34d399
    style I fill:#7c2d12,color:#fff,stroke:#fb923c
```

#### Estimating the arrival range

H6 takes the 10th and 90th percentiles of the relevant historical error distribution and adds them to H4's predicted arrival.

| Historical error percentile | Adjustment | Arrival time |
|---|---:|---:|
| 10th percentile | −26 min | 17:04 |
| H4 prediction | 0 min | 17:30 |
| 90th percentile | +36 min | 18:06 |

This produces an estimated **80% arrival range of 17:04–18:06**. On the held-out test dataset, these nominal 80% ranges contained **79.25% of actual arrivals**.

#### Estimating connection risk

Suppose your connecting train departs at 18:15 and you need 15 minutes to change platforms. Your latest safe arrival is therefore 18:00, leaving 30 minutes of slack beyond the predicted arrival.

```mermaid
flowchart TD
    A["Connecting train departure<br/>18:15"]
    B["Required transfer time<br/>15 minutes"]
    C["Latest safe arrival<br/>18:00"]
    D["H4 predicted arrival<br/>17:30"]
    E["Available slack<br/>30 minutes"]
    F["How often did historical prediction errors<br/>exceed 30 minutes?"]
    G["Estimated deadline risk<br/>13%"]

    A --> C
    B --> C
    C --> E
    D --> E
    E --> F --> G

    style C fill:#065f46,color:#fff,stroke:#34d399
    style D fill:#1e3a5f,color:#fff,stroke:#60a5fa
    style E fill:#713f12,color:#fff,stroke:#fbbf24
    style G fill:#7f1d1d,color:#fff,stroke:#f87171
```

H6 calculates the proportion of historical prediction errors that exceed the passenger's available slack.

$$
P(\text{Late arrival}) =
\frac{\text{Historical errors exceeding available slack}}
{\text{Total historical errors in the relevant group}}
$$

In this example, an estimated **13% risk** means approximately 13 in every 100 comparable historical prediction errors would have been large enough to push the arrival beyond the cutoff.

The same calculation applies to exams, appointments, meetings and airport transfers.

*The journey-specific figures above follow the mocked frontend demonstration. H6 estimates the probability of arriving after a fixed deadline. Actual connection outcomes also depend on onward departure times and transfer conditions. Historical risk estimates can underestimate uncertainty, particularly on longer journeys.*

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
Intelligent work was almost entirely handled by the team, the AI agents were used for assistance, calculations and grunt work.

The arrival and risk estimates come from statistical models and historical errors. A language model does not generate the passenger’s forecast.

## Data and credits

Historical runs come from the [Indian Railways Runs dataset](https://huggingface.co/datasets/yadavsaurabh/indian-railways-runs). Timetable checks used [Indian Railways GTFS and NTES material](https://github.com/Neo2308/indianrailways-gtfs). Weather research used Open-Meteo and ECMWF/Copernicus ERA5. The integrated app uses RailRadar for railway updates and OpenWeather for weather information when configured.

The public checkout contains the demo, application code, methods and aggregate results. Full research reruns require separately stored inputs. Model-backed serving also requires verified model files.
