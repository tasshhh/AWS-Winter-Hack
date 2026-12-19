import test from "node:test";
import assert from "node:assert/strict";
import { match, readJourney, clock, trains } from "./src/services/journey.js";
const j = { id: "12004", date: "2026-12-18", from: 0, to: 3, start: 1000 };
test("search by name or number", () => {
  for (const q of ["12004", "LUCKNOW sha"]) assert.equal(match(q)[0].id, j.id);
});
test("three distinct estimates", () => {
  const d = readJourney(j, 1000);
  assert.deepEqual([d.scheduled, d.carry, d.predicted].map(clock), [
    "2:00 PM",
    "3:00 PM",
    "3:35 PM",
  ]);
});
test("journey survives schedule and retains its final simulated observation", () => {
  assert.ok(readJourney(j, 1000 + 200 * 60000));
  const final = readJourney(j, 1000 + 214 * 60000);
  assert.equal(final.completed, true);
  assert.equal(final.last.code, final.dest.code);
  assert.equal(final.predicted, final.scheduled + final.delay);
  assert.deepEqual(readJourney(j, 1000 + 9999 * 60000), final);
  assert.equal(readJourney({ ...j, stoppedAt: j.start }, 1000 + 9999 * 60000).completed, false);
});
test("overnight arrival relative to boarding day", () => {
  const late = { ...j, id: "12230", to: 4 };
  assert.equal(clock(readJourney(late, 1000).scheduled), "6:10 AM +1 day");
  assert.equal(
    clock(readJourney({ ...late, from: 2 }, 1000).scheduled),
    "6:10 AM",
  );
});
test("invalid or missing journeys", () => {
  for (const entry of [null, { ...j, id: "00000" }, { ...j, to: 0 }])
    assert.equal(readJourney(entry), null);
});
test("all demo routes and passenger pairs", () => {
  for (const t of trains)
    for (let i = 0; i < t.stops.length - 1; i++)
      for (let k = i + 1; k < t.stops.length; k++) {
        const d = readJourney({ ...j, id: t.id, from: i, to: k }, j.start);
        assert.equal(d.scheduled + d.delay, d.carry);
        assert.ok(d.ahead.every((s) => s.weather));
        assert.equal(d.ahead.at(-1).name, d.dest.name);
      }
});
