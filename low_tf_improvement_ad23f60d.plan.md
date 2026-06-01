---
name: low tf improvement
overview: خطة تنفيذية لتحويل نظام الفريمات الصغيرة إلى حلقة بحث وتدريب وتشخيص تقترح تعديلات استراتيجية قابلة للاختبار بدل مطاردة win rate فقط.
todos:
  - id: lowtf-metrics
    content: Add low-timeframe cost-aware acceptance metrics and breakeven-over-cost reporting.
    status: pending
  - id: suggestion-engine
    content: Create diagnostics-to-suggestions engine that proposes bounded strategy modifications after each run.
    status: pending
  - id: ranker-training
    content: Add LightGBM expected-value/ranking training path alongside calibrated win-probability training.
    status: pending
  - id: entry-zones
    content: Extend measured-level strategies to emit entry zones and anchors, not just entry points.
    status: pending
  - id: lowtf-rounds
    content: Add focused 1m/5m/15m research rounds driven by diagnostics and bounded hypotheses.
    status: pending
  - id: champion-loop
    content: Update continuous training to manage separate low-timeframe champion/challenger promotion.
    status: pending
isProject: false
---

# خطة تحسين 1m/5m/15m

## الهدف الحقيقي

الهدف ليس رفع win rate فقط، بل الوصول إلى صفقات قليلة وعالية الجودة على الذهب بحيث يكون:

- `win_rate >= 75%` فقط عندما يكون `net_expectancy > 0` بعد السبريد والانزلاق.
- كل تعديل على الدخول أو الخروج يمر عبر walk-forward وlockbox، لا عبر نتيجة واحدة جميلة.
- LightGBM يعمل كـ `trade selector/ranker` فوق استراتيجيات مرشحة، وليس كمولد إشارات حر.

## الوضع الحالي الذي سنبني عليه

- البحث منخفض الفريم موجود في [backend/research/spaces.py](backend/research/spaces.py) عبر rounds `3`, `5` إلى `17` للفريمات `1m/5m/15m`.
- التشخيص موجود في [backend/research/diagnostics.py](backend/research/diagnostics.py)، ويعرف أسباب الفشل مثل: التكاليف تبتلع الحركة، الستوب ضيق، الهدف بعيد، أو لا توجد edge أصلًا.
- التدريب الحالي في [backend/models/train.py](backend/models/train.py) جيد من ناحية calibration وpurged CV، لكنه يدرّب غالبًا على `meta_label` وليس على ترتيب الصفقات حسب العائد المتوقع.
- gating الحالي في [backend/engine/gating.py](backend/engine/gating.py) يحتاج أن يصبح cost-aware لكل فريم، خصوصًا 1m/5m.

## المعمارية المقترحة

```mermaid
flowchart TD
  Bars["MT5 XAUUSD Bars"] --> Features["Causal Features"]
  Features --> Candidates["Strategy Candidates"]
  Candidates --> Levels["Entry Zone, SL, TP Profiles"]
  Levels --> LightGBM["LightGBM Selector And Ranker"]
  LightGBM --> Gate["Cost Aware Gate"]
  Gate --> Backtest["Walk Forward Backtest"]
  Backtest --> Diagnostics["Failure Diagnostics"]
  Diagnostics --> Suggestions["Strategy Modification Suggestions"]
  Suggestions --> ResearchRounds["Next Bounded Research Round"]
```

## المرحلة 1: تثبيت معيار النجاح للفريمات الصغيرة

نضيف معيار قبول خاص بـ `1m/5m/15m` لأن التكلفة أعلى نسبيًا:

- لا تُقبل أي استراتيجية إذا كان متوسط الحركة gross قريبًا من تكلفة الصفقة.
- لا يُقبل `75% win rate` إلا إذا كان أعلى من breakeven بعد التكاليف بهامش واضح.
- نضيف مقاييس إلزامية في التقارير: `breakeven_win_rate`, `edge_over_breakeven`, `avg_win`, `avg_loss`, `profit_factor`, `cost_to_gross`, وعدد الصفقات بعد الفلترة.
- للفريم `1m`: لا يتم البحث العشوائي الواسع؛ نبدأ فقط باستراتيجيات قليلة ذات حركة مقاسة مثل ORB/CRT/VWAP/session، لأن السكالب العشوائي غالبًا يموت بالتكاليف.

## المرحلة 2: تحويل LightGBM إلى Ranker/Selector

بدل أن يكون LightGBM مجرد مصنف `win/loss`، نضيف طبقة تدريب تختبر ثلاثة أهداف:

- `P(win_after_cost)` كاحتمال معاير.
- `E[net_R]` أو `E[net_cash]` كقيمة متوقعة.
- تصنيف ثلاثي: `bad`, `small_win`, `strong_win` حتى لا يتساوى ربح صغير مع صفقة قوية.

الاختيار النهائي يكون:

- `P(win) >= breakeven_after_cost + margin`.
- `E[net_R] > 0`.
- الصفقة ضمن أعلى quantile فقط، مثل top `5%` أو `10%` للفريمات الصغيرة.

هذا يتطلب إضافة مسار تدريب جديد بجانب [backend/models/train.py](backend/models/train.py)، وليس استبداله بالكامل.

## المرحلة 3: تحسين مناطق الدخول

نركّز على أن كل استراتيجية تعطي `entry zone` وليس نقطة دخول وحيدة:

- Breakout: لا ندخل بعد امتداد كبير؛ نختبر pullback-to-breakout-level أو retest zone.
- ORB: الدخول بعد كسر opening range فقط إذا كان range أكبر من حد أدنى مقابل التكلفة.
- CRT/liquidity sweep: الدخول بعد الإغلاق داخل الرينج، مع منطقة قرب wick/range edge.
- VWAP: الدخول عند stretch واضح بعيد عن VWAP، مع منع الدخول إذا كان trend قوي ضد الصفقة.
- 1m: لا يتم أخذ كل signal؛ نجعله execution timeframe فقط، بينما bias من 5m/15m.

التعديل الأساسي في [backend/labeling/primary.py](backend/labeling/primary.py): الاستراتيجيات التي لديها `event` levels يجب أن ترجع `entry_zone_low`, `entry_zone_high`, `anchor_price`, وليس فقط `entry_idx` و`side`.

## المرحلة 4: تحسين الخروج وSL/TP

نختبر أربعة أنواع خروج بدل ATR ثابت فقط:

- `fixed_rr`: للمقارنة فقط.
- `structure`: ستوب خلف swing/range، وTP حسب risk.
- `event`: مستويات خاصة بالاستراتيجية مثل ORB/CRT.
- `adaptive_levels`: نموذج LightGBM regressor يتوقع MFE/MAE مثل الموجود في [scripts/train_levels.py](scripts/train_levels.py)، لكن لا يُقبل إلا إذا نجح في holdout مثل [scripts/validate_levels.py](scripts/validate_levels.py).

قاعدة مهمة: إذا أردنا 75% win rate، نستخدم TP قريب وSL أوسع فقط عندما يثبت أن الاحتمال أعلى من breakeven بعد التكلفة، وليس كهدف ثابت.

## المرحلة 5: مولّد اقتراحات تعديل بعد الفحص والتدريب

نضيف وحدة جديدة تقرأ نتائج walk-forward والتشخيص وتخرج اقتراحات قابلة للتنفيذ، مثل:

- إذا `COSTS DOMINATE`: اقترح رفع `min_range_atr`, تقليل صفقات 1m، منع الجلسات الضعيفة، أو تكبير الهدف.
- إذا `STOPS TOO TIGHT`: اقترح توسيع SL أو breakeven-after-1R أو partial exit.
- إذا `TARGETS TOO FAR`: اقترح RR أقل، TP جزئي، أو timeout أقصر.
- إذا `regime/session specific`: اقترح فلتر regime/session محدد.
- إذا `NO GROSS EDGE`: اقترح إيقاف الاستراتيجية لهذا الفريم بدل تعديل الخروج.

المخرجات تكون ملف تقرير JSON/Markdown مثل:

- الاستراتيجية والفريم.
- سبب الفشل الأساسي.
- تعديل مقترح واحد أو اثنان فقط.
- round جديد محدود لاختبار التعديل.
- هل التعديل يستحق التنفيذ أم يجب إسقاط الاستراتيجية.

المكان الطبيعي لهذه الوحدة: [backend/research/diagnostics.py](backend/research/diagnostics.py) أو ملف جديد `backend/research/suggestions.py`.

## المرحلة 6: Research rounds جديدة مخصصة للفريمات الصغيرة

نضيف جولات جديدة في [backend/research/spaces.py](backend/research/spaces.py):

- Round A: 15m فقط، أفضل الاستراتيجيات measured-level: `orb`, `crt`, `vwap_revert`, `synth2`.
- Round B: 5m فقط، مع HTF bias من 15m وفلتر session/cost.
- Round C: 1m كـ execution فقط، لا bias مستقل.
- Round D: high-win-rate profiles، مثل `1:2` و`1:3`، لكن مع شرط `expected value > 0`.
- Round E: adaptive exits، يقارن `fixed_rr` ضد `AI-sized SL/TP` على lockbox.

نحافظ على البحث bounded حتى لا يتحول إلى curve fitting.

## المرحلة 7: Champion-Challenger للفريمات الصغيرة

نعدل [scripts/continuous_train.py](scripts/continuous_train.py) ليصبح عنده low-timeframe champion منفصل:

- champion لـ `15m`.
- champion لـ `5m`.
- `1m` لا يصبح champion إلا كمنفذ دخول داخل bias أعلى.

أي challenger لا يترقى إلا إذا:

- يربح في holdout.
- calibration مقبولة.
- عدد الصفقات كافٍ.
- لا يعتمد على fold واحد.
- يتفوق على champion السابق في `net_mean` وليس win rate فقط.

## المرحلة 8: التقارير والواجهة

في التقارير نعرض للمستخدم:

- أفضل فريم حالي.
- لماذا تم رفض الاستراتيجية.
- ما التعديل المقترح القادم.
- هل سبب الفشل دخول، خروج، تكلفة، أو عدم وجود edge.

في الواجهة لا نعرض “75%” كوعود. نعرض:

- `calibrated confidence`.
- `breakeven required win rate`.
- `expected R`.
- سبب عدم الدخول عند رفض الصفقة.

## ترتيب التنفيذ المقترح

1. أضف مقاييس low-TF cost-aware للتقارير والقبول.
2. أضف `suggestions.py` الذي يحول نتائج التشخيص إلى تعديلات مقترحة.
3. أضف rounds منخفضة الفريم مبنية على الاقتراحات، لا grid عشوائي كبير.
4. أضف تدريب `expected value / net_R` بجانب `P(win)`.
5. أضف entry zones للاستراتيجيات measured-level.
6. اربط continuous training بـ champion/challenger منفصل للفريمات الصغيرة.
7. شغّل leakage/freeze tests ثم walk-forward ثم lockbox قبل أي ترقية.

## النتيجة المتوقعة بصدق

أفضل فرصة ليست 1m مستقل. الاحتمال الأفضل هو:

- `15m` لاختيار setup.
- `5m` لتحسين منطقة الدخول.
- `1m` للتنفيذ فقط عند retest/zone.
- LightGBM يفلتر أعلى الصفقات حسب `expected value` و`P(win above breakeven)`.

هذا هو السيناريو الأكثر واقعية لتحسين نسبة نجاح الصفقات بدون تزيين، مع الحفاظ على الربحية بعد التكاليف.