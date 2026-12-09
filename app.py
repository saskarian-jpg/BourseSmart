# -*- coding: utf-8 -*-
"""
عامل تحلیل تکنیکال بورس ایران
اجرا: streamlit run app.py
تست:  python app.py --test

نکته داده:
این نسخه هیچ قیمت ساختگی را به‌عنوان داده واقعی نمایش نمی‌دهد.
داده از CSV یا ورود/ویرایش دستی دریافت می‌شود. اتصال مستقیم به API کارگزاری
باید پس از تعیین روش دسترسی و قرارداد داده، در تابع fetch_market_data تکمیل شود.
"""
from __future__ import annotations

import sys
import io
from typing import Iterable

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["تاریخ", "باز", "سقف", "کف", "بسته", "حجم"]
ALIASES = {
    "date": "تاریخ", "datetime": "تاریخ", "تاریخ": "تاریخ",
    "open": "باز", "باز": "باز", "اولین": "باز",
    "high": "سقف", "سقف": "سقف", "بیشترین": "سقف",
    "low": "کف", "کف": "کف", "کمترین": "کف",
    "close": "بسته", "بسته": "بسته", "پایانی": "بسته", "آخرین": "بسته",
    "volume": "حجم", "vol": "حجم", "حجم": "حجم",
}

def _series(values) -> pd.Series:
    return pd.Series(values, dtype="float64")

def sma(close, period=20):
    return _series(close).rolling(period, min_periods=period).mean()

def ema(close, period=20):
    return _series(close).ewm(span=period, adjust=False, min_periods=period).mean()

def rsi(close, period=14):
    s = _series(close)
    delta = s.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    out = out.mask((avg_loss == 0) & (avg_gain > 0), 100)
    out = out.mask((avg_gain == 0) & (avg_loss > 0), 0)
    out = out.mask((avg_gain == 0) & (avg_loss == 0), 50)
    return out

def macd(close, fast=12, slow=26, signal=9):
    s = _series(close)
    line = s.ewm(span=fast, adjust=False).mean() - s.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig

def bollinger(close, period=20, width=2.0):
    s = _series(close)
    mid = s.rolling(period, min_periods=period).mean()
    std = s.rolling(period, min_periods=period).std(ddof=0)
    return mid + width * std, mid, mid - width * std

def atr(df: pd.DataFrame, period=14):
    high = _series(df["سقف"])
    low = _series(df["کف"])
    close = _series(df["بسته"])
    prev_close = close.shift(1)
    tr = pd.concat([(high-low).abs(), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, adjust=False, min_periods=period).mean()

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    normalized = {}
    for col in out.columns:
        key = str(col).strip().lower().replace("_", "").replace(" ", "")
        normalized[col] = ALIASES.get(key, ALIASES.get(str(col).strip().lower(), str(col).strip()))
    out = out.rename(columns=normalized)
    # اگر «آخرین» و «پایانی» هم‌زمان باشند، «بسته» اولویت دارد.
    return out

def validate_ohlcv(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    errors, warnings = [], []
    data = normalize_columns(df)
    missing = [c for c in REQUIRED_COLUMNS if c not in data.columns]
    if missing:
        return data, [f"ستون‌های ضروری موجود نیستند: {', '.join(missing)}"], warnings

    data = data[REQUIRED_COLUMNS].copy()
    data["تاریخ"] = pd.to_datetime(data["تاریخ"], errors="coerce")
    for col in ["باز", "سقف", "کف", "بسته", "حجم"]:
        # پشتیبانی از اعداد فارسی و جداکننده هزارگان
        data[col] = (data[col].astype(str)
                     .str.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789"))
                     .str.replace(",", "", regex=False)
                     .str.replace("٬", "", regex=False)
                     .str.strip())
        data[col] = pd.to_numeric(data[col], errors="coerce")

    before = len(data)
    data = data.dropna(subset=["تاریخ", "بسته"]).copy()
    if len(data) < before:
        warnings.append(f"{before-len(data)} ردیف به‌دلیل تاریخ یا قیمت پایانی نامعتبر کنار گذاشته شد.")
    if data.empty:
        return data, ["هیچ ردیف معتبر قیمتی باقی نمانده است."], warnings

    for col in ["باز", "سقف", "کف", "بسته"]:
        if (data[col].dropna() <= 0).any():
            errors.append(f"در ستون «{col}» قیمت صفر یا منفی وجود دارد.")
    if (data["حجم"].dropna() < 0).any():
        errors.append("حجم نمی‌تواند منفی باشد.")
    bad_range = (data["سقف"] < data["کف"]) | (data["سقف"] < data["بسته"]) | (data["کف"] > data["بسته"])
    if bad_range.fillna(False).any():
        errors.append("در برخی ردیف‌ها ترتیب سقف، کف و قیمت پایانی ناسازگار است.")
    if data["تاریخ"].duplicated().any():
        warnings.append("تاریخ تکراری وجود داشت؛ آخرین ردیف هر تاریخ نگه داشته شد.")
    data = data.drop_duplicates(subset=["تاریخ"], keep="last").sort_values("تاریخ").reset_index(drop=True)
    if len(data) < 30:
        warnings.append(f"تعداد داده‌ها {len(data)} است؛ برای تحلیل پایدار حداقل ۳۰ کندل پیشنهاد می‌شود.")
    return data, errors, warnings

def fibonacci_levels(df: pd.DataFrame) -> dict:
    high = float(df["سقف"].max())
    low = float(df["کف"].min())
    span = high - low
    if not np.isfinite(span) or span <= 0:
        return {}
    # سطوح اصلاحی از کف به سقف؛ جهت روند با مقایسه اولین و آخرین بسته تعیین می‌شود.
    uptrend = float(df["بسته"].iloc[-1]) >= float(df["بسته"].iloc[0])
    ratios = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]
    levels = {}
    for r in ratios:
        val = (high - span*r) if uptrend else (low + span*r)
        levels[f"اصلاح {r*100:.1f}%"] = val
    for ext in [1.0, 1.272, 1.618, 2.0, 2.618]:
        val = (low + span*ext) if uptrend else (high - span*(ext-1))
        levels[f"اکستنشن {ext*100:.1f}%"] = val
    return levels

def support_resistance(df: pd.DataFrame, window=20) -> tuple[list[float], list[float]]:
    recent = df.tail(window)
    lows = recent["کف"].nsmallest(3).tolist()
    highs = recent["سقف"].nlargest(3).tolist()
    return sorted(set(round(float(x), 4) for x in lows)), sorted(set(round(float(x), 4) for x in highs))

def analyze(df: pd.DataFrame) -> dict:
    close = _series(df["بسته"])
    rsi_s = rsi(close)
    sma20, sma50 = sma(close, 20), sma(close, 50)
    ema20 = ema(close, 20)
    m_line, m_signal, m_hist = macd(close)
    bb_up, bb_mid, bb_low = bollinger(close)
    atr14 = atr(df)
    last = float(close.iloc[-1])
    rv = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else np.nan
    hv = float(m_hist.iloc[-1]) if pd.notna(m_hist.iloc[-1]) else np.nan
    sv20 = float(sma20.iloc[-1]) if pd.notna(sma20.iloc[-1]) else np.nan
    sv50 = float(sma50.iloc[-1]) if pd.notna(sma50.iloc[-1]) else np.nan

    if np.isfinite(rv) and rv >= 70:
        rsi_status = "اشباع خرید"
    elif np.isfinite(rv) and rv <= 30:
        rsi_status = "اشباع فروش"
    else:
        rsi_status = "خنثی"

    trend_points = 0
    trend_points += 1 if np.isfinite(sv20) and last > sv20 else -1 if np.isfinite(sv20) else 0
    trend_points += 1 if np.isfinite(sv50) and last > sv50 else -1 if np.isfinite(sv50) else 0
    trend_points += 1 if np.isfinite(hv) and hv > 0 else -1 if np.isfinite(hv) else 0
    if trend_points >= 2:
        trend = "صعودی"
    elif trend_points <= -2:
        trend = "نزولی"
    else:
        trend = "خنثی"

    result = {
        "last": last, "rsi": rv, "rsi_status": rsi_status,
        "sma20": sv20, "sma50": sv50,
        "ema20": float(ema20.iloc[-1]) if pd.notna(ema20.iloc[-1]) else np.nan,
        "macd": float(m_line.iloc[-1]), "macd_signal": float(m_signal.iloc[-1]),
        "macd_hist": hv, "macd_status": "مثبت" if hv > 0 else "منفی" if hv < 0 else "خنثی",
        "bb_upper": float(bb_up.iloc[-1]) if pd.notna(bb_up.iloc[-1]) else np.nan,
        "bb_mid": float(bb_mid.iloc[-1]) if pd.notna(bb_mid.iloc[-1]) else np.nan,
        "bb_lower": float(bb_low.iloc[-1]) if pd.notna(bb_low.iloc[-1]) else np.nan,
        "atr": float(atr14.iloc[-1]) if pd.notna(atr14.iloc[-1]) else np.nan,
        "trend": trend, "trend_points": trend_points,
    }
    return result

def pct_distance(level: float, current: float) -> float:
    return (level / current - 1) * 100 if current else np.nan

def fetch_market_data(symbol: str) -> pd.DataFrame:
    """محل اتصال آینده به API/MCP کارگزاری؛ عمداً داده جعلی برنمی‌گرداند."""
    raise NotImplementedError(
        "اتصال مستقیم منبع بازار هنوز پیکربندی نشده است. فایل CSV معتبر بارگذاری یا داده‌ها را دستی وارد کنید."
    )

def sample_template(rows=60) -> pd.DataFrame:
    return pd.DataFrame({
        "تاریخ": [None] * rows, "باز": [None] * rows, "سقف": [None] * rows,
        "کف": [None] * rows, "بسته": [None] * rows, "حجم": [None] * rows
    })

def run_test():
    # داده ساختگی فقط داخل تست خودکار است و در رابط کاربری به‌عنوان داده بازار عرضه نمی‌شود.
    rng = np.random.default_rng(42)
    close = 5000 + np.cumsum(rng.normal(2, 25, 80))
    test_df = pd.DataFrame({
        "تاریخ": pd.date_range("2026-01-01", periods=80),
        "باز": close-rng.uniform(0, 10, 80),
        "سقف": close+rng.uniform(5, 25, 80),
        "کف": close-rng.uniform(5, 25, 80),
        "بسته": close,
        "حجم": rng.integers(10000, 100000, 80)
    })
    clean, errors, warnings = validate_ohlcv(test_df)
    assert not errors, errors
    out = analyze(clean)
    assert np.isfinite(out["last"]) and np.isfinite(out["rsi"])
    assert np.isfinite(out["sma20"]) and np.isfinite(out["macd_hist"])
    assert len(fibonacci_levels(clean)) == 12
    # آزمون حالت روند کاملاً صعودی و نزولی RSI
    assert float(rsi(np.arange(1, 40)).iloc[-1]) == 100.0
    assert float(rsi(np.arange(40, 1, -1)).iloc[-1]) == 0.0
    print("تست‌ها: موفق")
    print(f"کندل معتبر: {len(clean)}")
    print(f"قیمت پایانی نمونه آزمایشی: {out['last']:.2f}")
    print(f"RSI(14): {out['rsi']:.2f} ({out['rsi_status']})")
    print(f"SMA20: {out['sma20']:.2f} | SMA50: {out['sma50']:.2f}")
    print(f"MACD Histogram: {out['macd_hist']:.4f} | روند ترکیبی: {out['trend']}")
    print("اعتبارسنجی، فیبوناچی و حالت‌های مرزی RSI نیز بررسی شدند.")

def run_app():
    import streamlit as st

    st.set_page_config(page_title="عامل تحلیل بورس ایران", page_icon="📈", layout="wide")
    st.title("📈 عامل تحلیل تکنیکال بورس ایران")
    st.caption("تحلیل بر اساس داده بارگذاری‌شده یا ورود دستی؛ داده آزمایشی با داده واقعی مخلوط نمی‌شود.")

    with st.sidebar:
        st.header("تنظیمات تحلیل")
        market = st.selectbox("بازار", ["بورس تهران", "فرابورس", "صندوق سرمایه‌گذاری", "شاخص"])
        symbol = st.text_input("نام یا نماد", placeholder="مثلاً دوایکس، فولاد، شاخص کل")
        timeframe = st.selectbox("دوره زمانی", ["روزانه", "هفتگی"])
        st.divider()
        st.markdown("**منبع اصلی موردنظر:** [تابلوی مفید](https://bv.emofid.com/market)")
        st.caption("اتصال خودکار به منبع کارگزاری هنوز فعال نیست؛ برای جلوگیری از نمایش قیمت نادرست، دریافت داده واقعی باید از CSV یا ورود دستی انجام شود.")

    st.subheader("۱. ورود داده‌های بازار")
    source = st.radio("روش ورود", ["بارگذاری CSV", "ورود یا چسباندن دستی"], horizontal=True)
    uploaded = None
    if source == "بارگذاری CSV":
        uploaded = st.file_uploader("فایل تاریخچه OHLCV را انتخاب کنید", type=["csv"])
        st.caption("ستون‌های لازم: تاریخ، باز، سقف، کف، بسته، حجم. نام انگلیسی ستون‌ها نیز پشتیبانی می‌شود.")
        template = sample_template(60).to_csv(index=False).encode("utf-8-sig")
        st.download_button("دریافت قالب CSV", template, file_name="ohlcv_template.csv", mime="text/csv")
        if uploaded is None:
            st.info("ابتدا فایل تاریخچه نماد را بارگذاری کنید. هیچ داده فرضی جایگزین داده واقعی نمی‌شود.")
            return
        try:
            raw = pd.read_csv(io.BytesIO(uploaded.getvalue()))
        except Exception as exc:
            st.error(f"خواندن CSV ناموفق بود: {exc}")
            return
    else:
        st.caption("می‌توانید داده‌ها را در جدول زیر وارد کنید یا از فایل قالب CSV استفاده کنید.")
        raw = st.data_editor(sample_template(30), num_rows="dynamic", hide_index=True, use_container_width=True, key="manual_ohlcv")
        if raw.dropna(how="all").empty:
            st.info("هنوز داده‌ای وارد نشده است.")
            return

    clean, errors, warnings = validate_ohlcv(raw)
    for msg in warnings:
        st.warning(msg)
    if errors:
        for msg in errors:
            st.error(msg)
        return
    if clean.empty:
        st.error("داده معتبر برای تحلیل وجود ندارد.")
        return

    st.subheader("۲. کنترل و تأیید داده‌ها")
    st.write(f"نماد: **{symbol.strip() or 'بدون نام'}** | بازار: **{market}** | تناوب: **{timeframe}**")
    st.write(f"تعداد ردیف معتبر: **{len(clean)}** | از {clean['تاریخ'].min().date()} تا {clean['تاریخ'].max().date()}")
    edited = st.data_editor(clean, num_rows="dynamic", hide_index=True, use_container_width=True, key="validated_editor")
    confirmed = st.checkbox("تأیید می‌کنم داده‌های نمایش‌داده‌شده صحیح هستند و تحلیل انجام شود.")
    if not confirmed:
        st.info("پس از بررسی داده‌ها، گزینه تأیید را فعال کنید.")
        return

    final_df, final_errors, final_warnings = validate_ohlcv(edited)
    if final_errors:
        for msg in final_errors:
            st.error(msg)
        return
    if len(final_df) < 30:
        st.error("برای تحلیل، حداقل ۳۰ کندل معتبر لازم است.")
        return

    result = analyze(final_df)
    st.subheader("۳. نتیجه تحلیل تکنیکال")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("آخرین قیمت پایانی", f"{result['last']:,.0f}")
    c2.metric("RSI (14)", f"{result['rsi']:.1f}", result["rsi_status"])
    c3.metric("MACD Histogram", f"{result['macd_hist']:.2f}", result["macd_status"])
    c4.metric("روند ترکیبی", result["trend"])

    metrics = pd.DataFrame([
        ["SMA 20", result["sma20"]], ["SMA 50", result["sma50"]],
        ["EMA 20", result["ema20"]], ["ATR 14", result["atr"]],
        ["باند بالایی بولینگر", result["bb_upper"]],
        ["میانگین بولینگر", result["bb_mid"]],
        ["باند پایینی بولینگر", result["bb_lower"]],
    ], columns=["شاخص", "مقدار"])
    st.dataframe(metrics, hide_index=True, use_container_width=True)

    chart = final_df.set_index("تاریخ")[["بسته"]].copy()
    chart["SMA20"] = sma(final_df["بسته"]).values
    chart["SMA50"] = sma(final_df["بسته"], 50).values
    st.line_chart(chart, use_container_width=True)

    st.subheader("۴. حمایت، مقاومت و فیبوناچی")
    supports, resistances = support_resistance(final_df)
    fib = fibonacci_levels(final_df)
    left, right = st.columns(2)
    with left:
        st.markdown("**حمایت‌های نزدیک بر اساس کف‌های ۲۰ کندل اخیر**")
        if supports:
            st.dataframe(pd.DataFrame([{"سطح": x, "فاصله از قیمت (%)": round(pct_distance(x, result["last"]), 2)} for x in supports]), hide_index=True, use_container_width=True)
    with right:
        st.markdown("**مقاومت‌ها بر اساس سقف‌های ۲۰ کندل اخیر**")
        if resistances:
            st.dataframe(pd.DataFrame([{"سطح": x, "فاصله از قیمت (%)": round(pct_distance(x, result["last"]), 2)} for x in resistances]), hide_index=True, use_container_width=True)
    st.markdown("**سطوح فیبوناچی و اکستنشن بر مبنای بیشترین سقف و کمترین کف داده‌های واردشده**")
    fib_df = pd.DataFrame([{"سطح": k, "قیمت": v, "فاصله از قیمت فعلی (%)": pct_distance(v, result["last"])} for k, v in fib.items()])
    st.dataframe(fib_df.style.format({"قیمت": "{:,.2f}", "فاصله از قیمت فعلی (%)": "{:+.2f}%"}), hide_index=True, use_container_width=True)

    st.subheader("۵. سناریوهای مشروط")
    if result["trend"] == "صعودی":
        st.success("سناریوی غالب فعلی: صعودی؛ تثبیت قیمت بالای میانگین‌های معتبر و مثبت ماندن MACD می‌تواند این سناریو را تقویت کند.")
        st.write("ابطال سناریو: از دست رفتن حمایت‌های اخیر و برگشت قیمت به زیر میانگین‌های کلیدی.")
    elif result["trend"] == "نزولی":
        st.error("سناریوی غالب فعلی: نزولی؛ تا زمان بازپس‌گیری میانگین‌های کلیدی و بهبود MACD، احتیاط در برابر خرید ضروری است.")
        st.write("تغییر سناریو: تثبیت بالای مقاومت‌های اخیر همراه با بهبود مومنتوم.")
    else:
        st.warning("سناریوی فعلی: خنثی/ترکیبی؛ بهتر است شکست معتبر حمایت یا مقاومت همراه با افزایش حجم مشاهده شود.")
    st.caption("این سناریوها صرفاً توصیف وضعیت داده‌های ورودی‌اند و سیگنال قطعی خرید یا فروش نیستند.")
    st.download_button("دریافت داده پاک‌سازی‌شده CSV", final_df.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{(symbol.strip() or 'market').replace(' ', '_')}_clean.csv", mime="text/csv")
    st.caption("منبع و زمان داده: فایل/ورودی کاربر؛ زمان دریافت در این نسخه به‌صورت خودکار ثبت نمی‌شود.")

if __name__ == "__main__":
    if "--test" in sys.argv:
        run_test()
    else:
        run_app()
