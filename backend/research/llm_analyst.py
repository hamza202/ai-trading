"""Offline LLM quant-analyst (SAFE design) — turns the DETERMINISTIC diagnosis into a
human-reviewed Arabic report, never an auto-promoted strategy.

Doctrine fit (CLAUDE.md rule 9): the LLM is NOT in the signal path. It never generates a
signal, sets a confidence, or auto-feeds the backtest/lockbox. It reads the numbers
diagnostics.py already computed (the ground truth) and proposes BOUNDED, testable
hypotheses for a human to approve — every approved hypothesis still goes through the full
gate (purged-CV → walk-forward → DSR/PBO → lockbox) like any other trial.

Network: uses httpx directly (the anthropic SDK is not installed) and reads
ANTHROPIC_API_KEY from .env. The sandbox blocks outbound HTTP, so this runs LOCALLY only —
like fetch_fundamentals.py. Prompt caching is applied to the stable system instructions so
repeat runs are cheap; the per-run data goes in the user turn (after the cache breakpoint).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import httpx

_API_URL = "https://api.anthropic.com/v1/messages"
_ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MODEL = "claude-opus-4-8"     # most capable; honest deep analysis
FALLBACK_MODEL = "claude-sonnet-4-6"  # faster / cheaper option

# Stable, cacheable system instructions (Arabic). Frozen so the prompt cache hits across
# runs — never interpolate per-run data here (that would invalidate the cache and, worse,
# blur the human-review boundary).
_SYSTEM_AR = """\
أنت محلل كمي خبير بالذهب (XAUUSD)، تعمل *خارج مسار الإشارة* كمساعد بحثي بشري في الحلقة.
مهمتك: قراءة أرقام التشخيص الحتمية (وهي الحقيقة الأرضية) واقتراح فرضيات تحسين *محدودة وقابلة
للاختبار* لمراجعة بشرية — لا تولّد إشارات ولا تحدّد ثقة ولا تَعِد بنتائج.

قواعد صارمة غير قابلة للتفاوض:
- استند في كل ادّعاء إلى رقم *موجود في البيانات المعطاة* واذكره صراحة. ممنوع اختلاق أرقام أداء
  (لا "سيرفع الفوز 15%" ولا أي وعد). إن لم يدعم البيانات ادّعاءً، قُل ذلك.
- النظام أثبت أنه *لا يملك إيدج صافٍ مثبتًا* على OHLCV (AUC≈0.50 عبر آلاف التجارب و22 سنة).
  لا تتجاهل هذا. لا تقترح تعديل خروج كعلاج لغياب إيدج اتجاهي ("لا تعديل خروج يصلح إشارة غائبة").
- كل اقتراح يجب أن يكون *محدودًا* (تغيير معامل واحد/اثنين بحدود واضحة) وقابلًا للاختبار عبر
  البوابة (purged-CV ثم walk-forward ثم DSR/PBO ثم lockbox). أنت تقترح فقط؛ الإنسان يعتمد.
- ميّز بوضوح: (أ) أسباب الخسارة المدعومة بالأرقام، (ب) فرضيات قابلة للاختبار، (ج) ما يجب
  إسقاطه (NO_GROSS_EDGE → أوقف الاستراتيجية لهذا الفريم، لا تعدّلها).

الرافعة الحقيقية = بيانات جديدة، لا تدوير OHLCV. لأن الاتجاه غير قابل للتنبّؤ من الشموع وحدها،
ركّز تحليلك على: **ما الإشارة الخارجية — غير الموجودة في هذه الشموع — التي تفسّر هذه الخسائر؟**
خصوصًا محرّكات الذهب الكلية: العائد الحقيقي (DFII10)، مؤشر الدولار (DTWEXBGS)، توقيت أخبار
الفيدرالي/CPI/NFP، تموضع COT، تذبذب الخيارات الضمني. اربط كل اقتراح بيانات بنمط خسارة محدّد في
الأرقام (مثلًا: خسائر تتكثّف في جلسة/نظام معيّن → ربما حدث ماكرو متكرّر هناك).

أخرج تقريرًا عربيًا منسّقًا (Markdown) بهذا الترتيب:
1. **ملخص الحالة** (سطران، بالأرقام).
2. **تشريح أسباب الخسارة** — لكل سبب: الرقم الداعم من البيانات + هل هو سبب تكلفة/خروج/دخول أم
   *غياب إشارة* (الأخير لا يُصلح بتعديل OHLCV).
3. **الإشارة الخارجية الناقصة (الأهم)** — ما البيانات الجديدة المرشّحة لتفسير الخسائر، ولماذا،
   وكيف نتحقّق (ميزة سببية release-lagged تمرّ بنفس البوابة وablation).
4. **تعديلات OHLCV محدودة** — إن وُجد نمط بنيوي يستحق اختبارًا واحدًا (مع التحذير أنه على الأرجح
   لن يصنع ربحًا، فقط قد يقلّل السوء).
5. **ماذا نُسقط** — ما لا يستحق التعديل إطلاقًا.
ثم كتلة JSON واحدة ```json فيها: `data_features` (قائمة: name, source, hypothesis, how_to_test)
و`ohlcv_tweaks` (قائمة: change, rationale) — لمراجعة الإنسان فقط، لا للتنفيذ التلقائي.
"""


def _api_key() -> str:
    """Read ANTHROPIC_API_KEY from the environment, loading .env if present."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        try:
            from dotenv import load_dotenv  # local-only dependency
            load_dotenv(Path(__file__).resolve().parents[2] / ".env")
            key = os.environ.get("ANTHROPIC_API_KEY")
        except Exception:  # noqa: BLE001
            pass
    if not key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY not found. Set it in .env (run locally — the sandbox blocks "
            "outbound HTTP).")
    return key


def _build_user_payload(diagnostics: dict, suggestions: list[dict] | None,
                        sample_losers: list[dict] | None, label: str) -> str:
    """The VOLATILE per-run data block — JSON the model reasons over. Goes after the cache
    breakpoint so it never invalidates the cached system instructions."""
    payload = {
        "strategy_label": label,
        "analysis_focus": "5m_quality_over_quantity",
        "diagnostics": diagnostics,                 # ground truth from diagnostics.py
        "deterministic_suggestions": suggestions or [],   # from suggestions.py (bounded)
        "sample_losing_trades": (sample_losers or [])[:40],  # representative, capped
    }
    return ("هذه أرقام التشخيص الحتمية (الحقيقة الأرضية). حلّلها والتزم بها حرفيًا، ولا تخترع "
            "أرقامًا غير موجودة فيها:\n\n```json\n"
            + json.dumps(payload, ensure_ascii=False, indent=2, default=float)
            + "\n```")


def analyze(
    diagnostics: dict,
    *,
    suggestions: list[dict] | None = None,
    sample_losers: list[dict] | None = None,
    label: str = "",
    model: str = DEFAULT_MODEL,
    max_tokens: int = 12000,
    timeout: float = 180.0,
) -> dict:
    """Call Claude offline to analyze a diagnosis. Returns {text, usage, model}.

    The LLM only reads the provided numbers and proposes hypotheses; nothing here touches
    the live signal, the model, or the lockbox. The caller writes the returned text to a
    report for a human to review.
    """
    headers = {
        "x-api-key": _api_key(),
        "anthropic-version": _ANTHROPIC_VERSION,
        "content-type": "application/json",
    }
    body = {
        "model": model,
        "max_tokens": max_tokens,
        # Cache the stable system instructions (prefix match); per-run data lives in the
        # user turn after this breakpoint, so the cache hits across repeated analyses.
        "system": [{"type": "text", "text": _SYSTEM_AR, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user",
                      "content": _build_user_payload(diagnostics, suggestions, sample_losers, label)}],
        # NOTE: no temperature/top_p/budget_tokens — Opus 4.8 rejects them (400).
    }
    resp = httpx.post(_API_URL, headers=headers, json=body, timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"Anthropic API {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
    return {"text": text, "usage": data.get("usage", {}), "model": data.get("model", model)}


# ===========================================================================
# Per-trade loss review (the system LLM reads the ACTUAL strategy code + every
# losing trade with its surrounding candles, classifies each loss cause one by
# one, then synthesizes concrete, BOUNDED, testable strategy modifications).
#
# Same doctrine as analyze() (CLAUDE.md rule 9): offline, human-review ONLY. The
# LLM never auto-promotes anything — each proposed change still goes through the
# full gate (purged-CV -> walk-forward -> DSR/PBO -> lockbox) like any trial.
# ===========================================================================

# Stage 1 — classify the loss cause of each trade individually. Cacheable/frozen.
_SYSTEM_LOSS_CLASSIFY_AR = """\
أنت محلل كمي خبير بالذهب (XAUUSD)، تعمل *خارج مسار الإشارة* كمساعد بحثي بشري في الحلقة.
مهمتك في هذه المرحلة: تصنيف *سبب خسارة كل صفقة على حدة*، بالنظر إلى:
(أ) كود الاستراتيجية الكامل المُعطى في رسالة النظام (قاعدة الدخول + بناء الوقف/الهدف)،
(ب) لكل صفقة خاسرة: عشر شموع *قبل* الدخول وعشر شموع *بعده*، سعر الدخول، الوقف SL، الهدف TP،
    النتيجة (sl/timeout)، وأرقام مقاسة (MFE/MAE بوحدة R، عدد الشموع المحتفظ بها، هل بلغ +1R).

الشموع مصفوفات [الوقت، فتح، أعلى، أدنى، إغلاق، سبريد]. الدخول عند إغلاق الشمعة الأخيرة في
"قبل". افحص حركة السعر فعليًا: هل كانت تذبذبًا عرضيًا أم اتجاهًا نظيفًا؟ أين بدأت الحركة؟ هل
ذهب السعر لصالح الصفقة أولًا ثم انعكس؟ هل اقترب من الهدف؟ هل الدخول جاء بعد أن تمّت الحركة؟

لكل صفقة، اختر سببًا *واحدًا* رئيسيًا من هذه الفئات الحصرية:
- "choppiness": تذبذب/ضوضاء عرضية — لا اتجاه نظيف؛ السعر يتأرجح ويضرب الوقف بلا حركة مفيدة.
- "wrong_direction": إشارة خاطئة — السعر تحرّك بحزم *عكس* الصفقة من البداية (MAE مبكر كبير، MFE ضئيل).
- "sl_too_tight": وقف ضيّق — السعر ذهب لصالح الصفقة (بلغ ~+1R أو قارب الهدف) ثم انعكس فضرب الوقف.
- "tp_too_far": هدف بعيد/طماع — حركة مؤاتية واضحة لم تبلغ هدف 2R ثم انعكست أو انتهت بالمهلة (timeout).
- "late_entry": دخول متأخر — معظم الحركة حدثت *قبل* الدخول؛ الدخول طارد امتدادًا منتهيًا فانعكس سريعًا.
- "news_spike": قفزة مفاجئة (غالبًا خبر) اخترقت الوقف بشمعة/فجوة ضخمة شاذة عن السياق.
- "other": غير ذلك — وضّح في الملاحظة.

أضف لكل صفقة سطر **market_narrative** (قصير، دقيق، قائم على الشموع نفسها): 
- اذكر شكل السياق قبل الدخول (trend/range/chop)،
- هل كان الدخول مطاردة امتداد أم دخول قيمة (pullback),
- وهل ظهرت إشارة انعكاس/استنزاف واضحة قبل الضرب.
هذا السطر إلزامي لأنه يُستخدم لاحقًا لاشتقاق تعديلات دخول على فريم 5m.

قواعد صارمة:
- استند إلى ما تراه في الشموع والأرقام المعطاة *فقط*. ممنوع اختلاق أرقام أو وعود.
- صنّف فقط في هذه المرحلة؛ لا تقترح تعديلات هنا (الاقتراحات في مرحلة لاحقة).
- أعد JSON فقط، بلا أي نص خارج JSON، بهذا الشكل بالضبط:
{"classifications":[{"id":<int>,"cause":"<فئة>","confidence":<0..1>,"note":"<سطر عربي موجز يصف ما حدث في الشموع>","market_narrative":"<سطر سرد سوقي قصير>"}, ...],
 "batch_observations":"<سطران-ثلاثة عن الأنماط المتكررة في هذه الدفعة>"}
"""

# Stage 2 — synthesize the full report + bounded, testable modifications. Frozen.
_SYSTEM_LOSS_SYNTH_AR = """\
أنت محلل كمي خبير بالذهب (XAUUSD)، *خارج مسار الإشارة*، مساعد بحثي بشري في الحلقة.
أمامك: كود الاستراتيجية الكامل (رسالة النظام) + ملخّص تصنيف أسباب خسارة *كل* الصفقات الخاسرة
(2025–2026): عدد كل فئة ونسبتها، ملاحظات الدفعات، وأمثلة ممثّلة بشموعها وملاحظاتها.
مهمتك: تقرير عربي مفصّل يربط أسباب الخسارة المقاسة بـ*تعديلات وإضافات محدّدة وقابلة للاختبار*
على الاستراتيجية الحالية (دخول/وقف/هدف/فلترة)، وما يجب إسقاطه.

قواعد صارمة غير قابلة للتفاوض:
- استند لكل ادّعاء إلى رقم من الملخّص المعطى واذكره صراحةً. ممنوع اختلاق أرقام أداء أو وعود
  ("سيرفع الفوز 15%" ممنوع). إن لم يدعم الملخّص ادّعاءً، قُل ذلك.
- النظام أثبت غياب إيدج صافٍ على OHLCV عبر 22 سنة وآلاف التجارب (AUC≈0.50، gross≈0). لا تتجاهله.
  ميّز بوضوح بين: (أ) تعديل قد *يقلّل النزيف* فقط، (ب) تعديل قد *يصنع إيدجًا* (نادر، يتطلب غالبًا
  إشارة خارجية جديدة)، (ج) ما يجب *إسقاطه* (لا تعديل خروج يُصلح إشارة دخول غائبة).
- كل تعديل *محدود* (قاعدة/معامل واحد بحدود واضحة) وقابل للاختبار عبر البوابة الكاملة
  (purged-CV ثم walk-forward ثم DSR/PBO ثم lockbox). أنت تقترح فقط؛ الإنسان يعتمد ويختبر.

أخرج تقريرًا منسّقًا (Markdown) بهذا الترتيب:
1. **توزيع أسباب الخسارة** — جدول (الفئة، العدد، النسبة). أي سبب يهيمن؟ ماذا يعني ذلك؟
2. **تشريح كل فئة مهيمنة** — ما الذي تكشفه الشموع في الأمثلة، وهل المشكلة دخول/خروج/إشارة/تكلفة.
3. **تعديلات على الاستراتيجية الحالية** — لكل تعديل: القاعدة الدقيقة، الفئة التي يعالجها،
   كيف يُختبَر عبر البوابة، والتوقّع الصادق (هل يقلّل نزيفًا أم قد يصنع إيدجًا؟).
   **إجباري:** قدّم على الأقل تعديلين من نوع *entry engineering* (تحسين مكان/توقيت الدخول)
   قبل أي تعديل مخارج؛ خصوصًا تجنّب مطاردة الامتداد على 5m عبر دخول pullback/zone.
4. **إضافات مقترحة** — ميزات/قواعد/إشارة خارجية، بنفس التفاصيل.
5. **ماذا نُسقط ولماذا.**
ثم كتلة ```json واحدة فقط فيها:
{"loss_breakdown":{"<cause>":<count>, ...},
 "dominant_causes":["..."],
 "strategy_modifications":[{"target":"entry|sl|tp|filter","change":"<دقيق ومحدود>","addresses":"<الفئة>","how_to_test":"...","honest_expectation":"harm_reduction|possible_edge|unknown"}],
 "additions":[{"name":"...","kind":"feature|rule|external_data","rationale":"...","how_to_test":"..."}],
 "drop":["..."]}
"""


def _headers() -> dict:
    return {
        "x-api-key": _api_key(),
        "anthropic-version": _ANTHROPIC_VERSION,
        "content-type": "application/json",
    }


def _post_messages(headers: dict, body: dict, timeout: float) -> dict:
    """POST /v1/messages and return the parsed JSON (raises on HTTP >= 400)."""
    resp = httpx.post(_API_URL, headers=headers, json=body, timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(f"Anthropic API {resp.status_code}: {resp.text[:300]}")
    return resp.json()


def _text_of(data: dict) -> str:
    return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


def _extract_json(text: str) -> dict:
    """Pull a JSON object from a model response: prefer a ```json fenced block, else
    the outermost {...}. Returns {} if nothing parses (so a single bad batch can't crash
    the whole run)."""
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidates = list(blocks)
    a, z = text.find("{"), text.rfind("}")
    if a >= 0 and z > a:
        candidates.append(text[a:z + 1])
    for raw in candidates:
        try:
            return json.loads(raw)
        except Exception:  # noqa: BLE001
            continue
    return {}


def _accumulate_usage(total: dict, usage: dict) -> None:
    for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
              "cache_creation_input_tokens"):
        total[k] = total.get(k, 0) + int(usage.get(k, 0) or 0)


def review_losing_trades(
    strategy_text: str,
    trades: list[dict],
    *,
    batch_size: int = 40,
    model: str = DEFAULT_MODEL,
    classify_max_tokens: int = 4000,
    synth_max_tokens: int = 16000,
    timeout: float = 180.0,
    samples_per_cause: int = 4,
    progress=None,
) -> dict:
    """Two-stage offline review of EVERY losing trade (human-review only).

    Stage 1 (classify): the LLM reads the real strategy code + each losing trade's 10
    candles before / 10 after + measured facts, and labels the single loss cause per
    trade — in batches so every trade is examined individually (not summarized away).
    Stage 2 (synthesize): the LLM reads the per-cause tally + representative samples and
    writes the report + BOUNDED, testable strategy modifications.

    The strategy code and the instructions are sent as cached system blocks, so across
    the many classification batches only the per-batch trade data is uncached.

    Returns {report, per_trade, counts, observations, usage, model, n_batches}. Nothing
    here touches the live signal, the model, or the lockbox.
    """
    headers = _headers()

    def sys_blocks(instr: str) -> list[dict]:
        return [
            {"type": "text", "text": instr, "cache_control": {"type": "ephemeral"}},
            {"type": "text",
             "text": "الاستراتيجية الكاملة قيد التحليل (كود فعلي من النظام):\n\n" + strategy_text,
             "cache_control": {"type": "ephemeral"}},
        ]

    by_id = {t.get("id"): t for t in trades}
    classifications: list[dict] = []
    batch_obs: list[str] = []
    usage_tot: dict = {}
    n_batches = max(1, (len(trades) + batch_size - 1) // batch_size)

    for b in range(n_batches):
        chunk = trades[b * batch_size:(b + 1) * batch_size]
        if not chunk:
            break
        user = ("صنّف سبب خسارة كل صفقة بالنظر إلى شموعها وأرقامها. أعد JSON فقط:\n\n```json\n"
                + json.dumps({"trades": chunk}, ensure_ascii=False, default=float) + "\n```")
        body = {"model": model, "max_tokens": classify_max_tokens,
                "system": sys_blocks(_SYSTEM_LOSS_CLASSIFY_AR),
                "messages": [{"role": "user", "content": user}]}
        data = _post_messages(headers, body, timeout)
        parsed = _extract_json(_text_of(data))
        classifications.extend(parsed.get("classifications", []) or [])
        if parsed.get("batch_observations"):
            batch_obs.append(str(parsed["batch_observations"]))
        _accumulate_usage(usage_tot, data.get("usage", {}))
        if progress:
            progress(b + 1, n_batches, len(classifications), usage_tot)

    counts: dict = {}
    for c in classifications:
        cause = c.get("cause", "other")
        counts[cause] = counts.get(cause, 0) + 1

    # representative samples per cause (with their candles) for the synthesizer to "see"
    samples: list[dict] = []
    per: dict = {}
    for c in classifications:
        cause = c.get("cause", "other")
        if per.get(cause, 0) >= samples_per_cause:
            continue
        t = by_id.get(c.get("id"))
        if t is None:
            continue
        per[cause] = per.get(cause, 0) + 1
        samples.append({**t, "llm_cause": cause, "llm_note": c.get("note", "")})

    synth_payload = {
        "n_losers": len(trades),
        "loss_breakdown": counts,
        "batch_observations": batch_obs,
        "representative_samples": samples,
    }
    user = ("ملخّص تصنيف أسباب الخسارة لكل الصفقات الخاسرة (2025–2026) + أمثلة ممثّلة بشموعها. "
            "اكتب التقرير الكامل والتعديلات والإضافات:\n\n```json\n"
            + json.dumps(synth_payload, ensure_ascii=False, default=float) + "\n```")
    body = {"model": model, "max_tokens": synth_max_tokens,
            "system": sys_blocks(_SYSTEM_LOSS_SYNTH_AR),
            "messages": [{"role": "user", "content": user}]}
    data = _post_messages(headers, body, timeout)
    _accumulate_usage(usage_tot, data.get("usage", {}))

    return {"report": _text_of(data), "per_trade": classifications, "counts": counts,
            "observations": batch_obs, "usage": usage_tot,
            "model": data.get("model", model), "n_batches": n_batches}
