/* AgriGrid simulator v3 - line-by-line twin of env/farm_env.py (verified against Python in tests/parity_test.js) */
var SIM = (function () {
  'use strict';
  var NZ = 4, AREA = Math.PI * 300 * 300 / 4;
  var CROPS = ['Wheat', 'Wheat', 'Wheat', 'Wheat'];
  var CANOPY_RANGE = { 1: [0.02, 0.05], 2: [0.05, 0.15], 3: [0.15, 0.30], 4: [0.30, 0.50], 5: [0.50, 0.70], 6: [0.70, 0.90] };
  var PIVOTS = {};   /* filled by SIM.loadPivots(data.pivots) from data/pivot_zones.json */
  var KCMAX = [1.15, 1.15, 1.15, 1.15];
  var TAW = 60, IRR_MM = 3, IRR_VOL = IRR_MM / 1000 * AREA, TANK_CAP = 1500;
  var PUMP_FLOW = [0, 150, 400], PUMP_KWH = [0, 0.35, 0.50], BOOSTER_KWH = 0.15;
  var PV_KW = 120, BAT_KWH = 200, BAT_KW = 60, BAT_EFF = 0.92, MIN_PRESS = 0.15;
  var PASS_DAYS = [2, 7, 12, 17, 22, 27], PASS_HOUR = 11;
  var N_DOSE = 0.30, FERT_COST = 200, GROWTH = 0.08;
  var W_STRESS = 600, W_NSTRESS = 250, W_VIOL = 150, W_WASTE = 0.3;
  var DAYLIGHT_SUM = 7.639437268410976;
  var N_CSTATES = 1920;

  var SCENARIOS = {
    normal: {}, heatwave: { heatwave: true }, cloudy: { cloudy: true },
    pumpfail: { pump_derate: 0.5 }, satout: { sat_outage: true }, price2x: { price_mult: 2.0 }
  };

  function RNG(seed) {
    var a = seed >>> 0;
    var self = {
      next: function () {
        a = (a + 0x6D2B79F5) >>> 0;
        var t = Math.imul(a ^ (a >>> 15), 1 | a);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      },
      normal: function () {
        var u1 = self.next(), u2 = self.next();
        return Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2);
      }
    };
    return self;
  }

  function touPrice(h, mult) {
    var p = (h >= 18 && h < 22) ? 2.5 : (h >= 6 && h < 18) ? 1.5 : 1.0;
    return p * mult;
  }
  function clamp(x, lo, hi) { return Math.min(Math.max(x, lo), hi); }

  function Farm(opts) {
    opts = opts || {};
    this.days = opts.days || 30; this.T = this.days * 24;
    this.heatwave = !!opts.heatwave; this.cloudy = !!opts.cloudy;
    this.price_mult = opts.price_mult || 1.0; this.pump_derate = opts.pump_derate == null ? 1.0 : opts.pump_derate;
    this.sat_outage = !!opts.sat_outage; this.pivot = opts.pivot || 'Pivot_01';
  }
  var P = Farm.prototype;

  P._weather = function (rng) {
    var D = this.days, x = this.heatwave ? 38 : 30, bt = [], cl = [], d;
    for (d = 0; d < D; d++) {
      x += 0.6 * rng.normal();
      bt.push(Math.min(Math.max(x, 22), this.heatwave ? 46 : 40));
    }
    var lo = this.cloudy ? 0.25 : 0.75, hi = this.cloudy ? 0.70 : 1.0;
    for (d = 0; d < D; d++) cl.push(lo + (hi - lo) * rng.next());
    for (d = 1; d < D; d++) cl[d] = 0.6 * cl[d - 1] + 0.4 * cl[d];
    this.base_t = bt; this.cloud = cl;
  };
  P.sun = function (t) { var h = t % 24; return (h >= 6 && h <= 18) ? Math.sin(Math.PI * (h - 6) / 12) : 0; };
  P.pvFrac = function (t) { return this.sun(t) * this.cloud[Math.min(Math.floor(t / 24), this.days - 1)]; };
  P.temp = function (t) {
    var d = Math.min(Math.floor(t / 24), this.days - 1), h = t % 24;
    return this.base_t[d] + 6 * Math.sin(2 * Math.PI * (h - 9) / 24);
  };
  P._ndvi = function (i) { return 0.15 + 0.75 * this.canopy[i]; };
  P._ci = function (i) { return clamp(0.15 + 0.80 * this.nit[i], 0, 1); };
  P.yieldIndex = function () { var s = 0; for (var i = 0; i < NZ; i++) s += this.canopy[i]; return 100 * s / NZ; };

  P.obs = function () {
    var t = Math.min(this.t, this.T - 1), h = t % 24;
    return [Math.sin(2 * Math.PI * h / 24), Math.cos(2 * Math.PI * h / 24), this.tank / TANK_CAP]
      .concat(this.theta, this.ndvi_obs, this.ci_obs,
        [this.sat_age / 240, this.pvFrac(t), touPrice(h, this.price_mult) / 2.5, this.soc, (this.temp(t) - 20) / 30]);
  };

  P.reset = function (seed, pivot) {
    if (pivot) this.pivot = pivot;
    var rng = RNG(seed == null ? 0 : seed), i, k;
    this._weather(rng);
    this.theta = []; this.canopy = []; this.nit = [];
    for (i = 0; i < NZ; i++) this.theta.push(0.6 + 0.3 * rng.next());
    var secs = PIVOTS[this.pivot].sectors;
    for (i = 0; i < NZ; i++) {
      var u = [], c, v = 0;
      for (c = 0; c < 6; c++) u.push(rng.next());
      for (c = 1; c <= 6; c++) v += secs[i].frac[String(c)] * (CANOPY_RANGE[c][0] + (CANOPY_RANGE[c][1] - CANOPY_RANGE[c][0]) * u[c - 1]);
      this.canopy.push(v);
    }
    for (i = 0; i < NZ; i++) this.nit.push(0.35 + 0.45 * rng.next());
    var initNoise = []; for (i = 0; i < 2 * NZ; i++) initNoise.push(rng.normal());
    this.pass_u = []; for (k = 0; k < PASS_DAYS.length; k++) this.pass_u.push(rng.next());
    this.pass_noise = [];
    for (k = 0; k < PASS_DAYS.length; k++) { var row = []; for (i = 0; i < 2 * NZ; i++) row.push(rng.normal()); this.pass_noise.push(row); }
    this.p_clear = this.sat_outage ? 0 : (this.cloudy ? 0.35 : 0.75);
    this.t = 0; this.tank = 0.5 * TANK_CAP; this.soc = 0.5;
    this.ndvi_obs = []; this.ci_obs = [];
    for (i = 0; i < NZ; i++) this.ndvi_obs.push(this._ndvi(i) + 0.02 * initNoise[i]);
    for (i = 0; i < NZ; i++) this.ci_obs.push(this._ci(i) + 0.03 * initNoise[NZ + i]);
    this.sat_age = 0; this.sat_fresh = 0;
    this.stats = { cost: 0, fert_cost: 0, fert_n: 0, grid_kwh: 0, load_kwh: 0, pv_used: 0, wstress: 0, nstress: 0,
      viol: 0, waste_m3: 0, water_m3: 0, unmet_m3: 0, day_hours: 0, wds_hours: 0 };
    this.last = null; this.ret = 0;
    return this.obs();
  };

  /* returns {obs, reward, done}; this.last holds the hour's flows for the visuals */
  P.step = function (a) {
    var pm = Math.floor(a / 9), j = a % 9, zone = -1, fert = false, i;
    if (j >= 1) { zone = (j - 1) % 4; fert = j >= 5; }
    var t = this.t, h = t % 24, S = this.stats;

    var flow = PUMP_FLOW[pm] * this.pump_derate;
    var inflow = Math.min(flow, TANK_CAP - this.tank);
    var pumpKwh = inflow * PUMP_KWH[pm];
    this.tank += inflow;

    var viol = 0, booster = 0, depth = [0, 0, 0, 0], supplied = 0, dosed = false;
    if (zone >= 0) {
      var need = IRR_VOL, lowP = this.tank / TANK_CAP < MIN_PRESS;
      supplied = Math.min(need, this.tank);
      if (lowP || supplied < need) { viol = 1; S.unmet_m3 += need - supplied; }
      if (lowP) supplied *= 0.5;
      this.tank -= supplied;
      booster = supplied * BOOSTER_KWH;
      depth[zone] = supplied / AREA * 1000;
      S.water_m3 += supplied;
      if (fert && supplied > 0) { this.nit[zone] = Math.min(1, this.nit[zone] + N_DOSE); S.fert_cost += FERT_COST; S.fert_n += 1; dosed = true; }
    }

    var sun = this.sun(t), et0 = 0.9 * sun * (this.temp(t) / 30), sf = sun / DAYLIGHT_SUM;
    var wst = 0, nst = 0, wasteMm = 0, allOk = true;
    for (i = 0; i < NZ; i++) {
      var th = this.theta[i], ks = clamp(th / 0.5, 0, 1), fN = Math.min(1, 0.4 + 1.2 * this.nit[i]);
      var c = this.canopy[i], kc = KCMAX[i] * (0.25 + 0.75 * c);
      var aw = th * TAW - kc * et0 * ks + depth[i];
      var waste = Math.max(aw - TAW, 0);
      aw = Math.min(Math.max(aw, 0), TAW);
      this.theta[i] = aw / TAW;
      this.canopy[i] = Math.min(1, c + GROWTH * sf * c * (1 - c) * Math.min(ks, fN));
      this.nit[i] = Math.max(0, this.nit[i] - 0.03 * c * sf - 0.01 * waste);
      if (et0 > 0) wst += (1 - ks);
      if (sun > 0) nst += (1 - fN);
      if (ks < 1) allOk = false;
      wasteMm += waste;
    }
    var waste_m3 = wasteMm / 1000 * AREA;
    if (sun > 0) { S.day_hours += 1; if (allOk) S.wds_hours += 1; }

    var load = pumpKwh + booster, pv = PV_KW * this.pvFrac(t);
    var usedPv = Math.min(pv, load), surplus = pv - usedPv, deficit = load - usedPv;
    var be = this.soc * BAT_KWH, socBefore = this.soc, batFlow = 0;
    if (surplus > 0) { var ch = Math.min(surplus, BAT_KW, (BAT_KWH - be) / BAT_EFF); be += ch * BAT_EFF; batFlow = ch; }
    if (deficit > 0) { var dis = Math.min(deficit, BAT_KW, be * BAT_EFF); be -= dis / BAT_EFF; deficit -= dis; batFlow = -dis; }
    this.soc = be / BAT_KWH;
    var grid = deficit, price = touPrice(h, this.price_mult), cost = grid * price;
    var fcost = (fert && depth[zone] > 0) ? FERT_COST : 0;
    var reward = -(cost + fcost + W_STRESS * wst + W_NSTRESS * nst + W_VIOL * viol + W_WASTE * waste_m3);

    S.cost += cost; S.grid_kwh += grid; S.load_kwh += load; S.pv_used += usedPv;
    S.wstress += wst; S.nstress += nst; S.viol += viol; S.waste_m3 += waste_m3;

    this.sat_age += 1; this.sat_fresh = 0;
    var day = Math.floor(t / 24);
    if (h === PASS_HOUR) {
      var k = PASS_DAYS.indexOf(day);
      if (k >= 0) {
        if (this.pass_u[k] < this.p_clear) {
          var nz = this.pass_noise[k];
          for (i = 0; i < NZ; i++) this.ndvi_obs[i] = this._ndvi(i) + 0.02 * nz[i];
          for (i = 0; i < NZ; i++) this.ci_obs[i] = this._ci(i) + 0.03 * nz[NZ + i];
          this.sat_age = 0; this.sat_fresh = 1;
        } else this.sat_fresh = -1; /* pass happened but clouds blocked it */
      }
    }

    this.last = { t: t, h: h, pm: pm, zone: zone, fert: fert, dosed: dosed, inflow: inflow, supplied: supplied,
      pv: pv, load: load, grid: grid, batFlow: batFlow, price: price, cost: cost, reward: reward, viol: viol,
      wst: wst, nst: nst, waste_m3: waste_m3, et0: et0, temp: this.temp(t), cloud: this.cloud[Math.min(day, this.days - 1)] };
    this.ret += reward;
    this.t += 1;
    return { obs: this.obs(), reward: reward, done: this.t >= this.T };
  };

  /* ---------------- controllers ---------------- */
  function A(pump, zone, fert) { return pump * 9 + (zone < 0 ? 0 : zone + 1 + (fert ? 4 : 0)); }
  function argminIdx(v, exclude) {
    var best = -1;
    for (var i = 0; i < v.length; i++) { if (i === exclude) continue; if (best < 0 || v[i] < v[best]) best = i; }
    return best;
  }
  function hourFromObs(o) {
    var ang = Math.atan2(o[0], o[1]); ang = ((ang % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
    return Math.round(ang / (2 * Math.PI) * 24) % 24;
  }
  var C = {};
  C.fixed = function (o, env) {
    var t = env.t, h = t % 24, d = Math.floor(t / 24);
    if (h >= 6 && h < 18) { var zone = Math.floor((h - 6) / 3), fert = (d % 10 === 4) && (h - 6) % 3 === 0; return A(1, zone, fert); }
    return A(1, -1, false);
  };
  C.threshold = function (o) {
    var th = o.slice(3, 7), ci = o.slice(11, 15), tank = o[2], z = argminIdx(th);
    var pump = tank < 0.25 ? 2 : tank < 0.40 ? 1 : 0;
    if (th[z] < 0.55) return A(pump, z, ci[z] < 0.5);
    return A(pump, -1, false);
  };
  C.smart = function (o) {
    var th = o.slice(3, 7), ci = o.slice(11, 15), tank = o[2], pv = o[16], h = hourFromObs(o);
    var cheap = pv > 0.4 || h >= 22 || h < 6, z = argminIdx(th), zone = -1, fert = false;
    if (th[z] < 0.45 || (th[z] < 0.65 && cheap)) { zone = z; fert = ci[z] < 0.5; }
    else if (cheap) { var zn = argminIdx(ci); if (ci[zn] < 0.45 && th[zn] < 0.85) { zone = zn; fert = true; } }
    var pump = tank < 0.20 ? 2 : (tank < 0.90 && cheap) ? (pv > 0.6 ? 2 : 1) : 0;
    return A(pump, zone, fert);
  };
  function compactState(o) {
    var h = hourFromObs(o);
    var tod = (h >= 18 && h < 22) ? 4 : (h >= 22 || h < 6) ? 0 : 1 + Math.floor((h - 6) / 4);
    var tank = o[2], tb = tank < 0.15 ? 0 : tank < 0.30 ? 1 : tank < 0.60 ? 2 : 3;
    var th = o.slice(3, 7), dry = Math.min.apply(null, th);
    var db = dry < 0.35 ? 0 : dry < 0.5 ? 1 : dry < 0.65 ? 2 : 3;
    var cnt = 0; for (var i = 0; i < 4; i++) if (th[i] < 0.6) cnt++; cnt = Math.min(cnt, 2);
    var pvb = o[16] > 0.3 ? 1 : 0, sb = o[18] > 0.5 ? 1 : 0, nb = Math.min.apply(null, o.slice(11, 15)) < 0.5 ? 1 : 0;
    return ((((((tod * 4 + tb) * 4 + db) * 3 + cnt) * 2 + pvb) * 2 + sb) * 2 + nb);
  }
  function compactAction(c, o) {
    var pm = Math.floor(c / 5), ch = c % 5, th = o.slice(3, 7), ci = o.slice(11, 15), j;
    if (ch === 0) j = 0;
    else if (ch === 1) j = argminIdx(th) + 1;
    else if (ch === 2) j = argminIdx(th) + 5;
    else if (ch === 3) { var d = argminIdx(th); j = argminIdx(th, d) + 1; }
    else j = argminIdx(ci) + 5;
    return pm * 9 + j;
  }
  C.makeQ = function (policyStr) {
    return function (o) { return compactAction(parseInt(policyStr.charAt(compactState(o)), 16), o); };
  };

  function runEpisode(policy, seed, opts) {
    var env = new Farm(opts), o = env.reset(seed, opts && opts.pivot), done = false;
    while (!done) { var r = env.step(policy(o, env)); o = r.obs; done = r.done; }
    return env;
  }
  function metrics(env) {
    var s = env.stats;
    return { reward: env.ret, cost: s.cost + s.fert_cost, grid_kwh: s.grid_kwh, pv_share: s.pv_used / Math.max(s.load_kwh, 1e-9),
      wstress: s.wstress / env.days, nstress: s.nstress / env.days, wds: s.wds_hours / Math.max(s.day_hours, 1), viol: s.viol, water_m3: s.water_m3,
      waste_m3: s.waste_m3, fert_n: s.fert_n, yield_index: env.yieldIndex() };
  }

  return { loadPivots: function (p) { PIVOTS = p; }, PIVOTS: function () { return PIVOTS; }, Farm: Farm, C: C, SCENARIOS: SCENARIOS, CROPS: CROPS, NZ: NZ, TANK_CAP: TANK_CAP, PV_KW: PV_KW, BAT_KWH: BAT_KWH,
    IRR_VOL: IRR_VOL, PUMP_FLOW: PUMP_FLOW, AREA: AREA, PASS_DAYS: PASS_DAYS, PASS_HOUR: PASS_HOUR, KCMAX: KCMAX,
    runEpisode: runEpisode, metrics: metrics, touPrice: touPrice, compactState: compactState, compactAction: compactAction,
    hourFromObs: hourFromObs, RNG: RNG, A: A };
})();
if (typeof module !== 'undefined') module.exports = SIM;
