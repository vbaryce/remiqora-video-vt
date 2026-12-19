'use strict';
const test = require('node:test');
const assert = require('node:assert');
const { isOnline } = require('../src/bootstrap/checks');

const offline = async () => { throw new Error('network down'); };
const answer = async () => new Response('ok', { status: 200 });

test('isOnline: a momentary failure is retried, and one host answering is enough', async () => {
  let calls = 0;
  const flaky = async () => {
    calls++;
    if (calls <= 2) throw new Error('network down');   // the whole first round fails
    return new Response('ok', { status: 200 });
  };
  assert.strictEqual(await isOnline(flaky), true);
  assert.ok(calls > 2);
});

test('isOnline: offline only when every host fails in both rounds', async () => {
  assert.strictEqual(await isOnline(offline), false);
});

test('isOnline: the fallback implementation (net.fetch) can answer alone', async () => {
  assert.strictEqual(await isOnline(offline, answer), true);
});
