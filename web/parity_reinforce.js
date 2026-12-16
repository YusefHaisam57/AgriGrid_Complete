// node web/parity_reinforce.js   -> JS network (agents.js) must reproduce the PyTorch logits (tolerance 1e-3 because torch is float32)
global.SIM = { RNG: function () { return { next: Math.random }; }, hourFromObs: function () { return 0; } };
const AGENTS = require('./agents.js'), fs = require('fs');
const w = JSON.parse(fs.readFileSync(__dirname + '/reinforce_policy.json')), P = JSON.parse(fs.readFileSync(__dirname + '/../tests/reinforce_parity.json'));
let worst = 0, agree = 0;
P.obs.forEach((o, i) => { const lg = AGENTS.reinforceLogits(w, o); let am = 0, tm = 0;
  lg.forEach((v, j) => { worst = Math.max(worst, Math.abs(v - P.logits[i][j])); if (v > lg[am]) am = j; if (P.logits[i][j] > P.logits[i][tm]) tm = j; }); if (am === tm) agree++; });
console.log('vectors', P.obs.length, 'max |logit diff|', worst.toExponential(2), 'argmax agree', agree + '/' + P.obs.length);
if (worst > 1e-3 || agree !== P.obs.length) { console.log('FAIL'); process.exit(1); } console.log('OK');
