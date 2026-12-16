/* Trained agents running in the browser (weights exported from the PyTorch / NumPy checkpoints). Needs SIM (sim.js). */
var AGENTS = (function () {
  'use strict';
  function argmax(v) { var b = 0; for (var i = 1; i < v.length; i++) if (v[i] > v[b]) b = i; return b; }
  function dense(W, b, x, relu) {
    var out = new Array(W.length);
    for (var j = 0; j < W.length; j++) { var s = b[j], w = W[j]; for (var i = 0; i < x.length; i++) s += w[i] * x[i]; out[j] = relu && s < 0 ? 0 : s; }
    return out;
  }
  /* tabular Q-learning, state design A (identical to algos/q_learning/train_q.py::state_A) */
  function tod(h) { return (h >= 18 && h < 22) ? 4 : (h >= 22 || h < 6) ? 0 : 1 + Math.floor((h - 6) / 4); }
  function stateA(o) {
    var th = o.slice(3, 7), z = 0, i; for (i = 1; i < 4; i++) if (th[i] < th[z]) z = i;
    var d = th[z], db = d < 0.40 ? 0 : d < 0.50 ? 1 : d < 0.60 ? 2 : 3, t = o[2], tb = t < 0.15 ? 0 : t < 0.30 ? 1 : 2;
    var ci = Math.min(o[11], o[12], o[13], o[14]);
    var s = tod(SIM.hourFromObs(o));
    s = s * 3 + tb; s = s * 4 + z; s = s * 4 + db; s = s * 2 + (o[16] > 0.3 ? 1 : 0); s = s * 2 + (ci < 0.5 ? 1 : 0);
    return s;
  }
  function makeQ(w) { return function (o) { return argmax(w.Q[stateA(o)]); }; }
  /* DQN with Dueling head (the "all" variant), greedy */
  function makeDQN(w) {
    return function (o) {
      var z = dense(w['body.0.weight'], w['body.0.bias'], o, true); z = dense(w['body.2.weight'], w['body.2.bias'], z, true);
      var v = dense(w['v.weight'], w['v.bias'], z, false)[0], adv = dense(w['adv.weight'], w['adv.bias'], z, false), m = 0, i;
      for (i = 0; i < adv.length; i++) m += adv[i]; m /= adv.length;
      var q = adv.map(function (a) { return v + a - m; });
      return argmax(q);
    };
  }
  /* REINFORCE: stochastic policy, sampled with a seeded Mulberry32 stream so a replay is reproducible */
  function withFeatures(o) {   /* same as feats() in train_reinforce.py: relative moisture + one-hot of the driest sector */
    var th = o.slice(3, 7), z = 0, i, f = o.slice();
    for (i = 1; i < 4; i++) if (th[i] < th[z]) z = i;
    for (i = 0; i < 4; i++) f.push(th[i] - th[z]);
    for (i = 0; i < 4; i++) f.push(i === z ? 1 : 0);
    return f;
  }
  function reinforceLogits(w, o) {
    if (w.features) o = withFeatures(o);
    var z = dense(w['0.weight'], w['0.bias'], o, true); z = dense(w['2.weight'], w['2.bias'], z, true); return dense(w['4.weight'], w['4.bias'], z, false);
  }
  function makeReinforce(w, seed) {
    var rng = SIM.RNG((seed >>> 0) + 777);
    return function (o) {
      var lg = reinforceLogits(w, o), mx = Math.max.apply(null, lg), p = lg.map(function (x) { return Math.exp(x - mx); }), s = 0, i;
      for (i = 0; i < p.length; i++) s += p[i];
      var u = rng.next() * s, c = 0;
      for (i = 0; i < p.length; i++) { c += p[i]; if (u < c) return i; }
      return p.length - 1;
    };
  }
  return { stateA: stateA, makeQ: makeQ, makeDQN: makeDQN, makeReinforce: makeReinforce, reinforceLogits: reinforceLogits };
})();
if (typeof module !== 'undefined') module.exports = AGENTS;
