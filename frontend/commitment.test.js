import test from "node:test";
import assert from "node:assert/strict";
import { REFRESH_MS, validateCommitment, normalizeCommitment, demoRisk, shouldAlert, alertLevel, istTimestamp, updateTransferStations } from "./src/services/commitment.js";
import { readJourney } from "./src/services/journey.js";

const trip = {id:"12004",date:"2026-12-18",from:0,to:3,start:1000};
const personal = {type:"personal",date:"2026-12-18",time:"16:00",buffer:15,priority:3};
const connection = {...personal,type:"connection",train:"12003",station:"CNB",priority:1};
const risk = (commitment,t=trip) => demoRisk({...t,commitment}, readJourney(t,t.start));

test("commitment validates and normalizes all three paths",()=>{
  assert.equal(validateCommitment(personal,trip.date),"");
  assert.equal(validateCommitment(connection,trip.date),"");
  assert.equal(normalizeCommitment(connection).priority,5);
  assert.deepEqual(normalizeCommitment({type:"none",priority:5}),{type:"none"});
  assert.equal(risk({type:"none"}),null);
  assert.equal(risk(undefined),null);
  for(const c of [{type:""}, {...personal,buffer:""}, {...personal,buffer:-1},
    {...personal,priority:6}, {...personal,date:"2026-12-17"}, {...personal,time:"25:00"},
    {...connection,train:"123"}, {...connection,station:" "}]) assert.notEqual(validateCommitment(c,trip.date),"");
});
test("changing either end of a different-station transfer requires a fresh buffer entry",()=>{
  const manual = updateTransferStations(connection, "CNB", "CNB", "LJN");
  assert.equal(manual.buffer,"");
  assert.equal(manual.station,"LJN");
  assert.notEqual(validateCommitment(manual,trip.date),"");
  const entered = {...manual,buffer:"45"};
  assert.equal(validateCommitment(entered,trip.date),"");
  assert.equal(normalizeCommitment(entered).buffer,45);
  assert.equal(updateTransferStations(entered,"CNB","LKO").buffer,"");
  assert.equal(updateTransferStations(entered,"CNB","CNB","LKO").buffer,"");
  assert.equal(updateTransferStations(connection,undefined,"LKO").buffer,"");
  assert.equal(updateTransferStations(connection,"CNB","LKO").time,connection.time);
});
test("same-station buffers, unchanged station pairs and other commitments are not reset",()=>{
  const same = {...connection,buffer:"15"};
  assert.equal(updateTransferStations(same,"CNB","CNB"," cnb ").buffer,"15");
  const entered = {...connection,station:"LJN",buffer:"45"};
  assert.equal(updateTransferStations(entered,"CNB","CNB").buffer,"45");
  assert.equal(updateTransferStations(entered,"CNB","CNB","CNB").buffer,"45");
  assert.equal(updateTransferStations(entered,"CNB","LJN").buffer,"45");
  assert.equal(updateTransferStations(personal,"CNB","LJN"),personal);
  const none = {type:"none"};
  assert.equal(updateTransferStations(none,"CNB","LJN"),none);
});
test("IST deadline subtracts buffer; priority does not change Monte Carlo",()=>{
  const low = risk({...personal,priority:1});
  const high = risk({...personal,priority:5});
  assert.equal(low.deadline,istTimestamp(personal.date,"15:45"));
  assert.equal(low.probability,high.probability);
  assert.equal(risk(connection).probability,high.probability);
  assert.equal(risk(connection).priority,5);
  assert.ok(risk({...personal,buffer:60}).probability > low.probability);
  assert.ok(risk({...personal,time:"20:00"}).probability < low.probability);
});
test("overnight deadlines retain the correct IST day",()=>{
  const overnight = {...trip,id:"12230",to:4};
  const r = risk({...personal,date:"2026-12-19",time:"07:00"},overnight);
  assert.equal(r.deadline,istTimestamp("2026-12-19","06:45"));
  assert.ok(r.probability > 0 && r.probability <= 100);
  assert.ok(Number.isNaN(istTimestamp("2026-02-30","10:00")));
});
test("threshold crossings and material changes, not repeated identical alerts",()=>{
  assert.equal(REFRESH_MS,600000);
  assert.equal(alertLevel(25,1),"normal");
  assert.equal(alertLevel(25,5),"warning");
  assert.equal(alertLevel(30,5),"critical");
  const a={probability:25,level:"warning"};
  assert.equal(shouldAlert(null,a),true);
  assert.equal(shouldAlert(a,a),false);
  assert.equal(shouldAlert(a,{...a,probability:28}),false);
  assert.equal(shouldAlert(a,{...a,probability:15}),true);
  assert.equal(shouldAlert(a,{probability:30,level:"critical"}),true);
  assert.equal(shouldAlert(a,{probability:8,level:"normal"}),true);
  assert.equal(shouldAlert(null,{probability:2,level:"normal"}),false);
});
