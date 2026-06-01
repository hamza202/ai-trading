# تحليل خسائر 5m — confluence_ha (الخطوة ب: الإشارة الخارجية الناقصة)

> المحلّل: Claude Opus 4.8 (مباشرةً، لأن البيئة تحجب الشبكة — تشغيل `llm_analyze.py` محليًا يعطي نفس الناتج).
> المصدر: تشخيص `diagnostics.py` على `xauusd-m5-bid.csv` (1,119,116 شمعة، 2004→2026). أرقام فعلية، بلا اختلاق.
> **آمن: مراجعة بشرية فقط — لا ترقية تلقائية. تعتمد فرضية، ثم تُختبَر عبر البوابة الكاملة.**

## 1. ملخّص الحالة (بالأرقام)
على 32,880 صفقة: الفوز 41.3%، **الصافي −29/صفقة**، لكن **الإجمالي قبل التكلفة = +1.0/صفقة فقط** بينما التكلفة 30. أي: **لا إيدج اتجاهي تقريبًا (gross≈0)**، والتكلفة وحدها هي الخسارة. التشخيص الحتمي: `COSTS DOMINATE` + `BELOW BREAKEVEN` (فوز 41.3% < تعادل مطلوب 45.1%).

## 2. تشريح أسباب الخسارة
1. **غياب الإشارة (السبب الجذري):** gross = **+1.0/صفقة** ≈ صفر، و`cost_to_gross = 31×`. حتى بإلغاء كل التكاليف، +1.0 ضوضاء لا إيدج. **هذا سبب "غياب إشارة" — لا يُصلحه أي تعديل OHLCV** (دخول/خروج/ستوب).
2. **التكاليف تبتلع الحركة (ميكانيكي):** 30/صفقة على 5m (سبريد+انزلاق على فتحتين) مقابل حركة صافية ~0.
3. **هيمنة الـtimeout (71% = 23,269 صفقة):** الهدف (2R هيكلي) نادرًا ما يُبلَغ — السعر يتمشّى بلا اتجاه. والخاسرون بلغوا +1R بنسبة **5.3% فقط** → الدخول **في الاتجاه الخاطئ**، لا ستوب ضيّق (الستوب ليس المشكلة).
4. **بنية النظام (دليل، لا إيدج):** النظام الوحيد بإجمالي موجب هو **high-vol** (regime 2: gross **+13.9**، صافٍ −16)؛ و**trending** هو الأسوأ (gross **−6.9**) → الاستراتيجية **تُخطئ توقيت الاتجاهات**.
5. **بنية الجلسة:** خارج الجلسات (`none`) كارثي (**−49.7**)؛ نيويورك الأقل سوءًا صافيًا (−24).

## 3. الإشارة الخارجية الناقصة (الأهم — الخطوة ب)
كون gross≈0 عبر 22 سنة يعني أن **الاتجاه ليس في الشموع**. محرّكات الذهب خارجية. مرشّحات بيانات، كلٌّ مربوط بنمط خسارة مقاس:

| البيانات (المصدر) | الفرضية المربوطة بالأرقام | كيف نتحقّق |
|---|---|---|
| **العائد الحقيقي 10س `DFII10`** (FRED) | الذهب ≈ −العائد الحقيقي. خسائر **trending (gross −6.9)** على الأرجح لأن الاتجاهات يقودها العائد الحقيقي الذي تتأخّر الشموع عنه. | ميزة `fund_real_yield_chg5` (مبنية، خاملة) → هل ترفع gross نظام trending فوق 0 خارج العيّنة؟ |
| **مؤشر الدولار `DTWEXBGS`** (FRED) | الدولار↑ ⇒ الذهب↓. نفس منطق الاتجاه. | `fund_dollar_chg5` → ablation على نظام trending. |
| **توقيت أخبار FOMC/CPI/NFP** | **high-vol (regime 2) هو الوحيد بإجمالي موجب (+13.9)** — وتذبذب الذهب على 5m يتكثّف حول الإصدارات الكلية. | ميزة سببية "دقائق إلى/منذ حدث عالي الأثر" (`macro.py`, مبنية) → تعزل نافذة high-vol القابلة للتداول وتتفادى كارثة `none` (−49.7). |
| **تموضع COT / تذبذب الخيارات الضمني** | يفسّر استمرار الأنظمة (لماذا تدوم فترات الاتجاه/التذبذب). | ميزات أبطأ؛ تُختبَر لاحقًا بعد الأوّلين. |

**القاعدة:** كل ميزة سببية (release-lagged)، تمرّ بـ`feature-contract` + `leakage-audit` + ablation خارج العيّنة. إن لم ترفع gross فوق التكلفة في الأنظمة المستهدفة → تُسقَط.

## 4. تعديلات OHLCV محدودة (تقلّل السوء فقط، لا تصنع ربحًا)
- **احذف صفقات `none` (−49.7) و`asia` (gross سالب)** → اقصر على نيويورك/لندن في high-vol (مدعوم: `session_gate` + `regime_gate`). يقلّل أسوأ الخسائر، لا يخلق إيدج.
- لا تطارد هدف 2R على 5m: هيمنة الـtimeout تقول إنه غير قابل للبلوغ على هذا الفريم.

## 5. ماذا نُسقط
- `confluence`/`confluence_ha` على 5m **كاستراتيجية ربح مستقلّة** — gross≈0 مؤكَّد على 95k+33k صفقة. **لا تعدّل المخارج**؛ السبب غياب إشارة.

---

## الحكم الصادق
لن تجعل تعديلات OHLCV هذه الاستراتيجية رابحة (gross≈0 بنيوي). الرافعة الوحيدة الواقعية: **إدخال العائد الحقيقي + الدولار (FRED، مجاني) + ميزة توقيت حدث**، ثم اختبار هل ترفع gross فوق التكلفة **تحديدًا في نظامَي high-vol و trending** — حيث تشير الأرقام إلى وجود بنية. هذا المسار الوحيد بفرصة حقيقية.

```json
{
  "data_features": [
    {"name": "fund_real_yield_chg5", "source": "FRED DFII10", "hypothesis": "trending-regime losses (gross -6.9) are driven by real-yield moves the candles lag; gold ~ -real yield", "how_to_test": "ablation OOS: does gross in regime=trending turn >0 with this feature, gated through purged-CV+walk-forward+lockbox"},
    {"name": "fund_dollar_chg5", "source": "FRED DTWEXBGS", "hypothesis": "USD strength drives gold direction absent from OHLCV", "how_to_test": "same ablation on trending regime"},
    {"name": "macro_mins_to/since_high_impact", "source": "economic calendar CSV (macro.py)", "hypothesis": "high-vol regime (only +gross bucket, +13.9) clusters around FOMC/CPI/NFP; gate trades to event windows, avoid off-session (-49.7)", "how_to_test": "compare net in event-window vs outside, OOS through the gate"}
  ],
  "ohlcv_tweaks": [
    {"change": "session_gate=newyork/london + regime_gate=high_vol only", "rationale": "removes the -49.7 off-session and negative-gross asia trades; harm-reduction only, not an edge"}
  ]
}
```
