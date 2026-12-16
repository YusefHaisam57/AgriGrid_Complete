# ربط جزء يوسف (REINFORCE) ببقية المشروع — INTEGRATION GUIDE

## 1) الفكرة في سطرين
المشروع كله **عالم واحد** (environment واحد) و**واجهة واحدة** (state / action / reward / splits / eval).
كل واحد فينا (Q-learning, DQN, REINFORCE) بيكتب **الـ agent بس**؛ الـ environment والتقييم والـ splits **متجمدة ومشتركة**.
علشان كده الفولدر ده فيه نسخة من الـ env **متطابقة بايت-ببايت** مع الباقي، وفيه `ENV_FINGERPRINT.txt` + `scripts/check_env.py` تثبت ده.

## 2) العقد المشترك (لازم يفضل ثابت — ENV_VERSION = 3)
| الحاجة | القيمة | مين بيعتمد عليها |
|---|---|---|
| State | `Box(20)` float64: sin h, cos h, tank, θ×4, NDVI×4, CI×4, sat_age/240, pv, price/2.5, soc, (T−20)/30 | الكل. Q-learning بتقسّمه لخانات **جوه** الـ agent بتاعها، DQN و REINFORCE بياخدوه زي ما هو |
| Action | `Discrete(27)` = pump(3) × j(9) | الكل |
| Reward | `−(grid cost + fert + 600·water stress + 250·N stress + 150·viol + 0.3·waste)`، بنقسمه على `reward_scale=100` وقت التدريب فقط | الكل |
| Episode | 720 خطوة (30 يوم × 24 ساعة) | الكل |
| Splits | train: 01,04,05,11,12_A,12_B,13,16,22 · val: 08,10,19 (seeds 700–709) · test: 06,09,21 (seeds 1000–1019) | `eval.py` |
| Scenarios | normal, heatwave, cloudy, pumpfail, satout, price2x | `eval.py` |

لو واحد غيّر أي سطر في `env/` أو `configs/` → النتايج بتاعته **ماتتقارنش** بالباقي. `check_env.py` بيكشف ده فورًا.

## 3) واجهة الـ agent (اللي بيوصّل REINFORCE بـ eval.py)
```python
agent = PolicyAgent("results/reinforce/reinforce_lab_s0_best.pt")   # algos/reinforce/train_reinforce.py
action = agent.act(obs)        # obs: numpy (20,)  ->  int 0..26
```
أي algorithm عندنا لازم يوفر نفس الشكل: **كلاس يتحمّل من checkpoint ويعمل `.act(obs) -> int`**. ده كل اللي `eval.py` محتاجه.

### Checkpoint
`results/reinforce/reinforce_<variant>_s<seed>_{best,final}.pt` = `{"policy": state_dict, "variant": ...}`.
الشبكة: `20 → 128 → 128 → 27` (ReLU)، أسماء الأوزان `0.weight … 4.bias` (الموقع بيقرأ نفس الأسماء).
**`_best`** = أحسن validation أثناء التدريب (2 weather seeds). **`_final`** = آخر episode. التقييم الرسمي بيستخدم `_best`.

## 4) التجميع مع Hagar / Jana / Donya
1. كل واحد ينفّذ `python scripts/check_env.py` في فولدره — لازم SAME.
2. كل واحد بيشغّل `eval.py` على الـ val ويطلع ملف `.jsonl` بنفس الحقول (`RESULT_FIELDS`): algo, variant, train_seed, split, scenario, pivot, weather_seed, reward, cost, grid_kwh, pv_share, wstress, nstress, wds, water_m3, viol, yield_index.
3. التجميع = دمج الملفات (سطر لكل episode):
   ```
   cat yousef/results/eval_val_reinforce.jsonl hagar/eval_val_q.jsonl jana/eval_val_dqn.jsonl > all_val.jsonl
   python analyze.py all_val.jsonl --ref smart --out results/summary_val.md
   ```
   (baselines بتتكرر في كل ملف — `analyze.py` بيتعامل مع ده؛ الأنضف إنها تتحط مرة واحدة. على Windows استخدم `type a b > c` أو Python.)
4. **الـ test**: مرة واحدة بس بعد التجميد (الأربعاء 9/12): `python eval.py --algo reinforce --ckpt ... --split test --final`. الـ harness بيرفض من غير `--final` وبيسجّل كل استخدام في `results/test_access.log`.
5. لو عايز تحط جزء يوسف جوه الـ pack الكامل: انسخ `algos/reinforce/` + `scripts/` (الجديدة) + `results/reinforce/` وبس. مفيش حاجة تانية بتتغير.

## 5) ربط الموقع (website)
الموقع (الـ Artifact) بيشغّل **نسخة JavaScript من الـ env** (`web/sim.js`) متطابقة مع Python (parity test: 144 episode، فرق 2.6e-16) ويحمّل الأوزان من `agents.json`.
- تصدير: `python scripts/export_to_web.py --ckpt results/reinforce/reinforce_extended_s0_best.pt`
  → `web/reinforce_policy.json` (نفس شكل `agents.json["reinforce"]`) + `tests/reinforce_parity.json`.
- إثبات إن الشبكة في JS = PyTorch: `node web/parity_reinforce.js` (فرق logits ≈ 1e-4، نفس الـ argmax 144/144).
- النشر الفعلي: `python scripts/export_to_web.py --ckpt ... --merge <مسار agents.json بتاع الموقع>` ثم `python web/build_site.py` في الـ pack وإعادة النشر.
- **ملحوظة أمانة**: REINFORCE بيتنشر **stochastic** (بيسحب action من التوزيع). في Python السحب بـ `torch.Generator(12345)` وفي الموقع بـ Mulberry32 — يعني نفس الـ policy لكن **سلسلة العشوائية مختلفة**، فرقم موسم واحد في الموقع مش لازم يطابق رقم `eval.py` بالظبط. المتوسط على عدد كبير من الـ episodes هو اللي بيتقارن، مش موسم واحد.
- الموقع بيعرض كل الـ controllers بنفس الواجهة `function(obs, env) -> action`، فأي agent جديد (حتى لو من زميل) بيتضاف بـ `makeXxx(weights)` في `agents.js` وسطر في `buildCtrl()`.
