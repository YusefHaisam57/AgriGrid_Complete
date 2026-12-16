> **Merged project (REINFORCE + DQN): see MERGED.md first.**

# AgriGrid — جزء يوسف: REINFORCE (كامل ومستقل)

كل اللي محتاجه عشان تشغّل وتختبر وتقيّم وتصدّر REINFORCE موجود هنا. مفيش اعتماد على كود أي حد تاني.

## تشغيل سريع (Windows / Mac / Linux)
```
pip install -r requirements.txt
python scripts/check_env.py                 # لازم كله SAME
python -m tests.test_env                    # اختبارات الـ environment
python -m tests.test_reinforce              # اختبارات REINFORCE
python scripts/run_all.py --episodes 40 --seeds 0 --jobs 1     # smoke test ~ دقيقتين
python scripts/run_all.py --jobs 2          # التشغيل الكامل: 3 variants x 5 seeds (~70 دقيقة على 2 cores)
```
`run_all.py` بيتخطى أي run عنده `*_final.pt` فاضل، فلو اتقطع كمّل من مكانه. النتايج الجاهزة (5 seeds × 3 variants) **موجودة فعلًا** في `results/`.

## الـ algorithm (محاضرة 5)
REINFORCE = policy gradient بـ Monte-Carlo returns بدون bootstrapping. الشبكة بتطلع احتمالات الـ 27 action من الـ 20-dim state، وبنسحب منها (stochastic). بعد كل episode (30 يوم، 720 خطوة):
`G_t = r_t + γ·G_{t+1}` ثم `loss = −mean( log π(a_t|s_t) · A_t ) − β·entropy`. (γ = 0.99، الـ reward مقسوم على 100.)

| variant | الفرق |
|---|---|
| `original` | REINFORCE الأصلي: `A = G` بدون baseline ولا tricks، episode واحد/تحديث، lr 1e-3 |
| `lab` | تحسينات اللاب: normalise للـ returns + entropy 0.01 + grad-clip 1.0 + Adam lr 3e-3 |
| `extended` | baseline متعلَّم `V(s)` بدل الـ normalise + K=4 episodes/تحديث (لسه REINFORCE: returns كاملة، مفيش bootstrapping → مش actor-critic) |

الـ checkpoint المختار = أحسن validation أثناء التدريب. الـ policy بتتنشر stochastic (seed ثابت 12345 → قابل للتكرار).

## النتايج (validation: 3 pivots × 6 scenarios × 10 weather seeds = 180 episode، متوسط 5 training seeds)
| controller | reward | فرق عن smart (95% CI) | water saving vs fixed | الحكم |
|---|---:|---|---:|---|
| smart rule | −13,998 | — | 54% | الأقوى |
| threshold | −18,225 | −4,227 | 56% | |
| **REINFORCE extended** | **−19,627** (sd بين seeds 1,862) | −5,629 [−7,137, −4,138] | 48% | أحسن variant عندنا |
| REINFORCE lab | −22,644 | −8,645 | 47% | |
| REINFORCE original | −22,965 | −8,967 | 49% | |
| **REINFORCE extendedF** (extended + 8 مدخلات للرطوبة النسبية) | **−11,743** (sd 1,223) | **+2,255 [+1,180, +3,315]** | 52% | **أحسن من smart على الـ validation** (اقرأ AUDIT.md للتحفظات) |
| fixed schedule | −129,257 | −115,259 | — | |
| random | −193,696 | −179,698 | −58% | |

**الخلاصة بأمانة:** REINFORCE بيتفوق جدًا على الـ fixed (6.6×) وعلى random، وبيوفر ~48% مياه، وقريب من threshold، لكنه **لسه ما غلبش الـ smart ولا الـ threshold** — فمعيار النجاح 1 (غلب fixed و threshold في ≥4/6 سيناريوهات) = **FAIL** (غلب في سيناريو واحد: satout). الـ extended أحسن وأثبت من الباقيين (baseline بيقلل التباين). النتايج دي على الـ validation، الـ test لسه ما اتلمسش.
مقارنة الـ variants بتبيّن إن تحسينات اللاب لوحدها (`lab`) ماكانتش كفاية؛ اللي فرق هو الـ baseline المتعلَّم + batch.

> **جديد (7/12):** اقرأ `AUDIT.md` — فحص الكود كشف إن الـ policy الأصلية كانت بتسقي عشوائيًا، وإضافة مدخلات الرطوبة النسبية (`extendedF`) غلبت الـ smart على الـ validation. الجدول أعلاه من تشغيل الـ 3 variants الأصلية (النتايج على جهازك ممكن تختلف شوية).

## هيكل الفولدر
```
algos/reinforce/train_reinforce.py   الـ algorithm + PolicyAgent (act(obs)->int) + التدريب
env/                                 الـ environment المتجمد v3 + baselines + common  (نسخة مطابقة للمشروع)
configs/config.json  data/           الإعدادات والبيانات الحقيقية (من GeoJSON)
eval.py  analyze.py                  الـ harness الموحد (نفس اللي الكل بيستخدمه)
scripts/run_all.py                   الأمر الواحد لكل حاجة
scripts/run_grid.py                  تدريب variants × seeds بالتوازي
scripts/eval_reinforce.py            تقييم val + summary
scripts/diagnostics.py  policy_checks.py   فحوص إضافية (greedy، best/final، استهداف القطاع، ضوضاء السحب)
scripts/plot_curves.py               منحنيات التعلم للتقرير  -> results/reinforce_curves.png
scripts/export_to_web.py             تصدير الأوزان للموقع (+ parity)
scripts/check_env.py                 بيتأكد إن الـ env مطابق للباقي
tests/                               test_env (8) + test_reinforce (8)
web/                                 sim.js (توأم JS للـ env) + agents.js + reinforce_policy.json + parity_reinforce.js
results/reinforce/                   15 checkpoint (best + final) + curve.json لكل run
results/eval_val_reinforce.jsonl     نتايج كل episode        results/summary_val_reinforce.md   الجداول
INTEGRATION.md                       إزاي بيتربط بالباقي وبالموقع  <-- اقراه
```

## جدول زمني مقترح (الـ deadline 12/12)
- لحد الأربعاء 9/12: لو عايز تحسّن (مثلًا `--lr`, `--K`, `--entropy`: `python scripts/run_grid.py --algo reinforce --variants extended -- --lr 1e-3 --K 8`)، قيّم على **val** بس.
- الأربعاء 9/12: تجميد الـ checkpoints، وبعدها تقييم الـ test مرة واحدة (`--split test --final`).
- بعدها: التقرير والسلايدات (استخدم `results/reinforce_curves.png` والجداول).

## Data-driven water & electricity report (Dec 9)
`python -m analysis.data_driven_report --seeds 10 --learned` -> `results/data_driven_report.md`, `data_driven_pivots.csv`, `data_driven_sectors.csv`.
Real input = plant-health classes of the uploaded GeoJSON (initial canopy per sector). Weather/ET0/PV/price/soil/growth are SIMULATED (env v3).
"Conventional" = fixed schedule proxy. When real irrigation/meter logs exist: fill `data/real_logs_template.csv` format and run `python -m analysis.compare_with_real data/real_logs.csv`.
