"use strict";
importScripts("engine.js");
const ready = loadDemo("assets/");

// Only the newest request matters: a slow phone shouldn't work through every slider position.
let latest = 0;
onmessage = async ({ data: { job, rec, noise, snr } }) => {
  latest = job;
  try {
    const { demo, weights } = await ready;
    await new Promise((r) => setTimeout(r));
    if (job !== latest) return;
    postMessage({ job, cnn: cnnProbability(corrupt(demo.records[rec], noise, snr), demo, weights) });
  } catch (e) {
    postMessage({ job, error: String(e) });
  }
};
