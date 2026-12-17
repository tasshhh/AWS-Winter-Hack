# Fog Mode · Filmstrip B

Standalone React demo. Run npm ci, then npm run dev from this directory using Node 24. npm run lint, npm test and npm run build validate and bundle the app. Open dist/index.html directly for an offline preview. For dependable browser storage use a consistent localhost URL. No AWS account or API keys needed.

Try train 12004 from New Delhi to Kanpur Central, 12003 for recovery or 12230 overnight. Times are IST. The sample runs, dates, halts, delays, weather and model outputs are illustrative and unsuitable for travel planning. The selected date labels a replay starting at search time, including for past and future dates. The replay checks elapsed time every 15 seconds, advances through scripted observations, and returns to search on the simulated destination arrival. A new submitted search replaces the active trip in localStorage (fog-mode.demo.v1). Search without submitting retains the prior journey.

## Integration

Replace src/mock/trains.js and src/services/journey.js with an asynchronous adapter once the API contract is available. Use the run ID, boarding date and ordered passenger halts. Obtain observed delay, last reported station and full IST timestamps from the backend. Carry-forward is scheduled arrival plus observed delay. Keep the independent model result nullable. Use a confirmed destination observation for completion and show stale data with time if offline. The demo does not fetch real observations or call an ML model. No deployment or backend included.

## Credits

Photo credits are archival illustrations, separate from the selected journey. See Photo credits in the app and PHOTOS.md for attribution. Source Sans 3 is bundled under its included OFL. React, Motion, Tailwind CSS, Vite and Lucide are installed via npm. Design references include Almost Human Tech's filmstrip. OpenAI ChatGPT/Codex assisted with design and implementation. No generated imagery is bundled.
