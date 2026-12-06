"""
Piyasa Takip: canlı grafik, otomatik formasyon tespiti, al/sat sinyali
Kurulum : pip install streamlit yfinance plotly pandas numpy
Çalıştır: streamlit run piyasa_takip.py
UYARI   : Eğitim amaçlıdır, yatırım tavsiyesi değildir.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

VARLIKLAR = {
    "Altın (ons)": "GC=F", "Gümüş": "SI=F", "Paladyum": "PA=F", "Platin": "PL=F",
    "Bakır": "HG=F", "Ham Petrol (WTI)": "CL=F", "Brent Petrol": "BZ=F",
    "S&P 500": "^GSPC", "Nasdaq 100": "^NDX", "DAX": "^GDAXI",
    "BIST 100": "XU100.IS", "USD/TRY": "TRY=X",
}
VADELER = {
    "Kısa vade · 15 dk": ("15m", "30d"),
    "Kısa vade · 1 saat": ("1h", "90d"),
    "Uzun vade · Günlük": ("1d", "2y"),
    "Uzun vade · Haftalık": ("1wk", "10y"),
}

st.set_page_config(page_title="Piyasa Takip", layout="wide")


@st.cache_data(ttl=30, show_spinner=False)
def veri_al(sembol, aralik, donem):
    df = yf.download(sembol, interval=aralik, period=donem, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close"]].dropna()


def gostergeler(df):
    d = df.copy()
    c = d.Close
    for n in (20, 50, 200):
        d[f"SMA{n}"] = c.rolling(n).mean()
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["RSI"] = 100 - 100 / (1 + up / dn)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["SINYAL"] = d.MACD.ewm(span=9, adjust=False).mean()
    d["HIST"] = d.MACD - d.SINYAL
    std = c.rolling(20).std()
    d["BB_UST"], d["BB_ALT"] = d.SMA20 + 2 * std, d.SMA20 - 2 * std
    pc = c.shift()
    tr = pd.concat([d.High - d.Low, (d.High - pc).abs(), (d.Low - pc).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    return d


def formasyonlar(d, w=5):
    """Her kayıt: (konum, ad, yön[+1/-1], fiyat)"""
    o, h, l, c = d.Open.values, d.High.values, d.Low.values, d.Close.values
    s20 = d.SMA20.values
    n, out = len(d), []

    # --- Mum formasyonları ---
    for i in range(1, n):
        govde, aralik = abs(c[i] - o[i]), h[i] - l[i]
        if aralik == 0 or govde == 0 or np.isnan(s20[i]):
            continue
        alt, ust = min(o[i], c[i]) - l[i], h[i] - max(o[i], c[i])
        if alt >= 2 * govde and ust <= 0.5 * govde and c[i] < s20[i]:
            out.append((i, "Çekiç", 1, l[i]))
        if ust >= 2 * govde and alt <= 0.5 * govde and c[i] > s20[i]:
            out.append((i, "Kayan yıldız", -1, h[i]))
        if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1]:
            out.append((i, "Yutan boğa", 1, l[i]))
        if c[i - 1] > o[i - 1] and c[i] < o[i] and o[i] >= c[i - 1] and c[i] <= o[i - 1]:
            out.append((i, "Yutan ayı", -1, h[i]))

    # --- Hareketli ortalama kesişimleri ---
    for a, b, ad in (("SMA20", "SMA50", "SMA20/50"), ("SMA50", "SMA200", "SMA50/200")):
        fark = (d[a] - d[b]).values
        for i in range(1, n):
            if np.isnan(fark[i]) or np.isnan(fark[i - 1]):
                continue
            if fark[i - 1] <= 0 < fark[i]:
                out.append((i, f"Altın kesişim ({ad})", 1, c[i]))
            if fark[i - 1] >= 0 > fark[i]:
                out.append((i, f"Ölüm kesişimi ({ad})", -1, c[i]))

    # --- Direnç/destek kırılımı (20 bar) ---
    yuksek = d.High.rolling(20).max().shift().values
    dusuk = d.Low.rolling(20).min().shift().values
    for i in range(1, n):
        if np.isnan(yuksek[i]):
            continue
        if c[i] > yuksek[i] and not c[i - 1] > yuksek[i - 1]:
            out.append((i, "20 bar direnç kırılımı", 1, c[i]))
        if c[i] < dusuk[i] and not c[i - 1] < dusuk[i - 1]:
            out.append((i, "20 bar destek kırılımı", -1, c[i]))

    # --- Pivotlar: çift tepe/dip, omuz-baş-omuz ---
    ph = d.High.rolling(2 * w + 1, center=True).max().values == h
    pl = d.Low.rolling(2 * w + 1, center=True).min().values == l
    th = [i for i in np.where(ph)[0] if i >= w and i < n - w]
    tl = [i for i in np.where(pl)[0] if i >= w and i < n - w]

    for k in range(1, len(th)):
        i1, i2 = th[k - 1], th[k]
        if i2 - i1 >= 5 and abs(h[i1] - h[i2]) / h[i1] < 0.015 and l[i1:i2 + 1].min() < min(h[i1], h[i2]) * 0.98:
            out.append((i2, "Çift tepe", -1, h[i2]))
    for k in range(1, len(tl)):
        i1, i2 = tl[k - 1], tl[k]
        if i2 - i1 >= 5 and abs(l[i1] - l[i2]) / l[i1] < 0.015 and h[i1:i2 + 1].max() > max(l[i1], l[i2]) * 1.02:
            out.append((i2, "Çift dip", 1, l[i2]))
    for k in range(2, len(th)):
        a, b, e = th[k - 2], th[k - 1], th[k]
        if h[b] > h[a] * 1.015 and h[b] > h[e] * 1.015 and abs(h[a] - h[e]) / h[a] < 0.04:
            out.append((e, "Omuz-baş-omuz", -1, h[e]))
    for k in range(2, len(tl)):
        a, b, e = tl[k - 2], tl[k - 1], tl[k]
        if l[b] < l[a] * 0.985 and l[b] < l[e] * 0.985 and abs(l[a] - l[e]) / l[a] < 0.04:
            out.append((e, "Ters omuz-baş-omuz", 1, l[e]))

    return sorted(out, key=lambda x: x[0])


def sinyal(d, desenler):
    s, nedenler = d.iloc[-1], []
    puan = 0.0

    def ekle(p, metin):
        nonlocal puan
        puan += p
        nedenler.append(f"{'🟢' if p > 0 else '🔴'} {metin} ({p:+.1f})")

    if pd.notna(s.SMA50):
        ekle(1 if s.Close > s.SMA50 else -1, "Fiyat SMA50 " + ("üzerinde" if s.Close > s.SMA50 else "altında"))
    if pd.notna(s.SMA200):
        ekle(1 if s.SMA50 > s.SMA200 else -1, "SMA50 " + (">" if s.SMA50 > s.SMA200 else "<") + " SMA200 (ana trend)")
    if s.RSI < 30:
        ekle(1, f"RSI aşırı satım ({s.RSI:.0f})")
    elif s.RSI > 70:
        ekle(-1, f"RSI aşırı alım ({s.RSI:.0f})")
    ekle(1 if s.HIST > 0 else -1, "MACD histogram " + ("pozitif" if s.HIST > 0 else "negatif"))
    if pd.notna(s.BB_ALT) and s.Close < s.BB_ALT:
        ekle(1, "Fiyat Bollinger alt bandı altında")
    elif pd.notna(s.BB_UST) and s.Close > s.BB_UST:
        ekle(-1, "Fiyat Bollinger üst bandı üstünde")
    for i, ad, yon, _ in desenler:
        if i >= len(d) - 5:
            ekle(1.5 * yon, f"Formasyon: {ad}")

    if puan >= 3:
        karar = "GÜÇLÜ AL"
    elif puan >= 1.5:
        karar = "AL"
    elif puan <= -3:
        karar = "GÜÇLÜ SAT"
    elif puan <= -1.5:
        karar = "SAT"
    else:
        karar = "BEKLE"
    return karar, puan, nedenler


def grafik(d, desenler, adet=150):
    g = d.iloc[-adet:]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=g.index, open=g.Open, high=g.High, low=g.Low, close=g.Close, name="Fiyat"), 1, 1)
    for n, renk in (("SMA20", "#f5a623"), ("SMA50", "#4a90e2"), ("SMA200", "#9b59b6")):
        fig.add_trace(go.Scatter(x=g.index, y=g[n], name=n, line=dict(width=1.2, color=renk)), 1, 1)
    for n in ("BB_UST", "BB_ALT"):
        fig.add_trace(go.Scatter(x=g.index, y=g[n], name=n, line=dict(width=0.7, dash="dot", color="gray"), showlegend=False), 1, 1)

    bas = len(d) - adet
    for yon, sembol, renk in ((1, "triangle-up", "#16a34a"), (-1, "triangle-down", "#dc2626")):
        liste = [x for x in desenler if x[2] == yon and x[0] >= bas]
        if liste:
            fig.add_trace(go.Scatter(
                x=[d.index[x[0]] for x in liste], y=[x[3] for x in liste], mode="markers",
                marker=dict(symbol=sembol, size=12, color=renk, line=dict(width=1, color="white")),
                text=[x[1] for x in liste], hoverinfo="text+x",
                name="Alış formasyonu" if yon == 1 else "Satış formasyonu"), 1, 1)

    fig.add_trace(go.Scatter(x=g.index, y=g.RSI, name="RSI", line=dict(color="#e67e22")), 2, 1)
    fig.add_hline(y=70, line_dash="dot", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="green", row=2, col=1)
    fig.add_trace(go.Bar(x=g.index, y=g.HIST, name="Histogram", marker_color=np.where(g.HIST >= 0, "#16a34a", "#dc2626")), 3, 1)
    fig.add_trace(go.Scatter(x=g.index, y=g.MACD, name="MACD", line=dict(color="#4a90e2")), 3, 1)
    fig.add_trace(go.Scatter(x=g.index, y=g.SINYAL, name="Sinyal", line=dict(color="#f5a623")), 3, 1)
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], rangeslider_visible=False)
    fig.update_layout(height=780, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.02))
    return fig


# ------------------------------------------------------------------ ARAYÜZ
st.sidebar.title("⚙️ Ayarlar")
secim = st.sidebar.selectbox("Varlık", list(VARLIKLAR))
vade = st.sidebar.selectbox("Vade / Zaman dilimi", list(VADELER), index=1)
yenile = st.sidebar.slider("Otomatik yenileme (sn, 0 = kapalı)", 0, 300, 30, step=10)
st.sidebar.caption("Veri: Yahoo Finance (bazı piyasalarda ~15 dk gecikmeli olabilir).")

st.title("📈 Piyasa Takip & Sinyal Paneli")
st.warning("Bu araç eğitim amaçlıdır; yatırım tavsiyesi değildir. Sinyaller geçmiş verilerden hesaplanan göstergelere dayanır ve kâr garantisi vermez.")

sekme1, sekme2 = st.tabs(["Detaylı analiz", "Genel bakış"])


@st.fragment(run_every=yenile or None)
def detay():
    aralik, donem = VADELER[vade]
    try:
        df = veri_al(VARLIKLAR[secim], aralik, donem)
        if len(df) < 60:
            st.error("Yeterli veri alınamadı.")
            return
    except Exception as e:
        st.error(f"Veri alınamadı: {e}")
        return
    d = gostergeler(df)
    des = formasyonlar(d)
    karar, puan, nedenler = sinyal(d, des)
    son, onceki = d.Close.iloc[-1], d.Close.iloc[-2]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(secim, f"{son:,.2f}", f"{(son / onceki - 1) * 100:+.2f}%")
    c2.metric("Sinyal", karar, f"puan {puan:+.1f}")
    atr = d.ATR.iloc[-1]
    if puan > 0:
        c3.metric("Örnek stop (1.5×ATR)", f"{son - 1.5 * atr:,.2f}")
        c4.metric("Örnek hedef (3×ATR)", f"{son + 3 * atr:,.2f}")
    elif puan < 0:
        c3.metric("Örnek stop (1.5×ATR)", f"{son + 1.5 * atr:,.2f}")
        c4.metric("Örnek hedef (3×ATR)", f"{son - 3 * atr:,.2f}")
    st.plotly_chart(grafik(d, des), use_container_width=True)

    k1, k2 = st.columns(2)
    with k1:
        st.subheader("Sinyal gerekçeleri")
        for n in nedenler:
            st.write(n)
    with k2:
        st.subheader("Son formasyonlar")
        if des:
            tablo = pd.DataFrame(
                [(d.index[i].strftime("%Y-%m-%d %H:%M"), ad, "Yükseliş 🟢" if y > 0 else "Düşüş 🔴", f"{p:,.2f}")
                 for i, ad, y, p in des[-10:][::-1]],
                columns=["Zaman", "Formasyon", "Yön", "Fiyat"])
            st.dataframe(tablo, hide_index=True, use_container_width=True)
        else:
            st.write("Formasyon bulunamadı.")
    st.caption(f"Son güncelleme: {pd.Timestamp.now():%H:%M:%S}")


with sekme1:
    detay()

with sekme2:
    if st.button("Tüm varlıkları tara"):
        satirlar = []
        with st.spinner("Taranıyor..."):
            for ad, sym in VARLIKLAR.items():
                try:
                    kv = gostergeler(veri_al(sym, "1h", "90d"))
                    uv = gostergeler(veri_al(sym, "1d", "2y"))
                    kk, kp, _ = sinyal(kv, formasyonlar(kv))
                    uk, up_, _ = sinyal(uv, formasyonlar(uv))
                    satirlar.append((ad, f"{uv.Close.iloc[-1]:,.2f}", f"{(uv.Close.iloc[-1] / uv.Close.iloc[-2] - 1) * 100:+.2f}%",
                                     f"{kk} ({kp:+.1f})", f"{uk} ({up_:+.1f})"))
                except Exception:
                    satirlar.append((ad, "-", "-", "veri yok", "veri yok"))
        st.dataframe(pd.DataFrame(satirlar, columns=["Varlık", "Fiyat", "Günlük %", "Kısa vade (1s)", "Uzun vade (günlük)"]),
                     hide_index=True, use_container_width=True)
