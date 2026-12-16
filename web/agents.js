/*
 * Browser-side policies corresponding to the frozen Python agents.
 * Q state design A matches algos/q_learning/train_q.py::state_A.
 * REINFORCE extendedF uses the same 8 engineered features as the Python policy.
 */
var AGENTS = (function () {
  'use strict';

  function argmax(values) {
    var best = 0;
    for (var i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
    return best;
  }

  function dense(weights, biases, input, applyRelu) {
    var output = new Array(weights.length);
    for (var j = 0; j < weights.length; j++) {
      var sum = biases[j];
      var row = weights[j];
      for (var i = 0; i < input.length; i++) sum += row[i] * input[i];
      output[j] = applyRelu && sum < 0 ? 0 : sum;
    }
    return output;
  }

  function power(obs) {
    var hour = SIM.hourFromObs(obs);
    var pv = obs[16];
    if (hour >= 18 && hour < 22) return 4;
    if (hour >= 22 || hour < 6) return 0;
    if (pv > 0.60) return 3;
    if (pv > 0.35) return 2;
    return 1;
  }

  function tankBin(obs) {
    return obs[2] < 0.22 ? 0 : obs[2] < 0.45 ? 1 : obs[2] < 0.85 ? 2 : 3;
  }

  function stateA(obs) {
    var theta = obs.slice(3, 7);
    var driest = 0;
    var countDry = 0;
    for (var i = 1; i < 4; i++) if (theta[i] < theta[driest]) driest = i;
    for (var j = 0; j < 4; j++) if (theta[j] < 0.55) countDry++;
    countDry = countDry >= 2 ? 1 : 0;
    var dry = theta[driest];
    var dryBin = dry < 0.45 ? 0 : dry < 0.55 ? 1 : dry < 0.65 ? 2 : 3;
    var ci = obs.slice(11, 15);
    var minCi = Math.min(ci[0], ci[1], ci[2], ci[3]);
    var state = power(obs);
    state = state * 4 + tankBin(obs);
    state = state * 4 + driest;
    state = state * 4 + dryBin;
    state = state * 2 + countDry;
    state = state * 2 + (ci[driest] < 0.55 ? 1 : 0);
    state = state * 2 + (minCi < 0.45 ? 1 : 0);
    return state;
  }

  function makeQ(weights) {
    if (!weights || !Array.isArray(weights.Q) || weights.Q.length !== 2560) {
      throw new Error('Q policy must contain the 2,560-state design-A table.');
    }
    return function (obs) {
      var state = stateA(obs);
      if (state < 0 || state >= weights.Q.length) throw new Error('Q state out of range: ' + state);
      var action = argmax(weights.Q[state]);
      if (action < 0 || action >= 27) throw new Error('Q policy produced an invalid action: ' + action);
      return action;
    };
  }

  function makeDQN(weights) {
    return function (obs) {
      var hidden = dense(weights['body.0.weight'], weights['body.0.bias'], obs, true);
      hidden = dense(weights['body.2.weight'], weights['body.2.bias'], hidden, true);
      var value = dense(weights['v.weight'], weights['v.bias'], hidden, false)[0];
      var advantage = dense(weights['adv.weight'], weights['adv.bias'], hidden, false);
      var mean = 0;
      for (var i = 0; i < advantage.length; i++) mean += advantage[i];
      mean /= advantage.length;
      var q = advantage.map(function (item) { return value + item - mean; });
      return argmax(q);
    };
  }

  function withFeatures(obs) {
    var theta = obs.slice(3, 7);
    var driest = 0;
    var result = obs.slice();
    for (var i = 1; i < 4; i++) if (theta[i] < theta[driest]) driest = i;
    for (var j = 0; j < 4; j++) result.push(theta[j] - theta[driest]);
    for (var k = 0; k < 4; k++) result.push(k === driest ? 1 : 0);
    return result;
  }

  function reinforceLogits(weights, obs) {
    var input = weights.features ? withFeatures(obs) : obs;
    var hidden = dense(weights['0.weight'], weights['0.bias'], input, true);
    hidden = dense(weights['2.weight'], weights['2.bias'], hidden, true);
    return dense(weights['4.weight'], weights['4.bias'], hidden, false);
  }

  function makeReinforce(weights, seed) {
    var rng = SIM.RNG((seed >>> 0) + 777);
    return function (obs) {
      var logits = reinforceLogits(weights, obs);
      var maxLogit = Math.max.apply(null, logits);
      var probabilities = logits.map(function (item) { return Math.exp(item - maxLogit); });
      var total = 0;
      for (var i = 0; i < probabilities.length; i++) total += probabilities[i];
      var target = rng.next() * total;
      var cumulative = 0;
      for (var j = 0; j < probabilities.length; j++) {
        cumulative += probabilities[j];
        if (target < cumulative) return j;
      }
      return probabilities.length - 1;
    };
  }

  return {
    stateA: stateA,
    makeQ: makeQ,
    makeDQN: makeDQN,
    makeReinforce: makeReinforce,
    reinforceLogits: reinforceLogits,
    withFeatures: withFeatures
  };
})();

if (typeof module !== 'undefined') module.exports = AGENTS;
