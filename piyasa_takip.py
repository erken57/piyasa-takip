"""
Piyasa Takip v2: her şey grafiğin üstünden kontrol edilir
Kurulum : pip install streamlit yfinance plotly pandas numpy
Çalıştır: streamlit run piyasa_takip.py
UYARI   : Eğitim amaçlıdır, yatırım tavsiyesi değildir.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf
from plotly.subplots import make_subplots

GRUPLAR = {
    "Emtia": {"Altın": "GC=F", "Gümüş": "SI=F", "Paladyum": "PA=F", "Platin": "PL=F",
              "Bakır": "HG=F", "WTI Petrol": "CL=F", "Brent": "BZ=F"},
    "Rasyo": {"Altın/Gümüş": "GC=F/SI=F", "Altın/Platin": "GC=F/PL=F",
              "Altın/Paladyum": "GC=F/PA=F", "Altın/Bakır": "GC=F/HG=F"},
    "Endeks": {"S&P 500": "^GSPC", "Nasdaq 100": "^NDX", "DAX": "^GDAXI", "BIST 100": "XU100.IS"},
    "Parite": {"EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "JPY=X", "USD/CHF": "CHF=X",
               "AUD/USD": "AUDUSD=X", "USD/CAD": "CAD=X", "NZD/USD": "NZDUSD=X", "EUR/GBP": "EURGBP=X",
               "EUR/JPY": "EURJPY=X", "EUR/TRY": "EURTRY=X", "USD/TRY": "TRY=X"},
}
VARLIKLAR = {ad: sym for g in GRUPLAR.values() for ad, sym in g.items()}
# ad: (yfinance aralığı, dönem, yeniden örnekleme)
TF = {
    "1 dk": ("1m", "7d", None), "5 dk": ("5m", "60d", None), "15 dk": ("15m", "60d", None), "30 dk": ("30m", "60d", None),
    "1 saat": ("1h", "730d", None), "4 saat": ("1h", "730d", "4h"),
    "Günlük": ("1d", "5y", None), "Haftalık": ("1wk", "10y", None), "Aylık": ("1mo", "max", None),
}
ARALIK_DK = {"1 dk": 1, "5 dk": 5, "15 dk": 15, "30 dk": 30, "1 saat": 60, "4 saat": 240, "Günlük": 1440,
             "Haftalık": 10080, "Aylık": 43200}
GORUNUR = 200  # grafikte gösterilen mum sayısı


def fmt(x):  # pariteler için 4, diğerleri için 2 ondalık
    return f"{x:,.4f}" if abs(x) < 10 else f"{x:,.2f}"


st.set_page_config(page_title="Piyasa Takip", layout="wide")


def _indir(sembol, aralik, donem):
    df = yf.download(sembol, interval=aralik, period=donem, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Open", "High", "Low", "Close"]].dropna()


def _oran(a_, b_):
    a_, b_ = a_.align(b_, join="inner")
    df = pd.DataFrame({"Open": a_.Open / b_.Open, "Close": a_.Close / b_.Close})
    df["High"] = pd.concat([df.Open, df.Close, a_.High / b_.High], axis=1).max(axis=1)
    df["Low"] = pd.concat([df.Open, df.Close, a_.Low / b_.Low], axis=1).min(axis=1)
    return df[["Open", "High", "Low", "Close"]].dropna()


@st.cache_data(ttl=10, show_spinner=False)
def veri_al(sembol, tf):
    aralik, donem, ornek = TF[tf]
    if "/" in sembol:  # rasyo: ilk varlık / ikinci varlık
        s1, s2 = sembol.split("/")
        a_, b_ = _indir(s1, aralik, donem), _indir(s2, aralik, donem)
        df = _oran(a_, b_)
    else:
        df = _indir(sembol, aralik, donem)
    if ornek:
        df = df.resample(ornek).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    return df


def gostergeler(df):
    d = df.copy()
    c = d.Close
    for n in (20, 50, 200):
        d[f"SMA{n}"] = c.rolling(n).mean()
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["RSI"] = 100 - 100 / (1 + up / dn)
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    d["MACD"] = e12 - e26
    d["SINYAL"] = d.MACD.ewm(span=9, adjust=False).mean()
    d["HIST"] = d.MACD - d.SINYAL
    std = c.rolling(20).std()
    d["BB_UST"], d["BB_ALT"] = d.SMA20 + 2 * std, d.SMA20 - 2 * std
    pc = c.shift()
    tr = pd.concat([d.High - d.Low, (d.High - pc).abs(), (d.Low - pc).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    return d


def formasyonlar(d, w=5):
    """Her formasyon bir sözlük. tip='figur' ise çizgi ve hedefi vardır, 'isaret' ise sadece işaret."""
    o, h, l, c = d.Open.values, d.High.values, d.Low.values, d.Close.values
    s20 = d.SMA20.values
    n, out = len(d), []

    def ekle(ad, yon, bas, son, tip, isaret, cizgiler=None, hedef=None, grp=None, tur=None, etk=None):
        if grp is None:
            grp = ("kirilim" if ad.endswith("kırılımı") else "geo") if tip == "figur" else ""
        out.append(dict(ad=ad, yon=yon, bas=bas, son=son, tip=tip, isaret=isaret, grp=grp, tur=tur or ad,
                        cizgiler=cizgiler or [], hedef=hedef, ulasti=False, etk=etk or []))

    def tekrar_sil(tur, bas):  # aynı türden üst üste binen eski formasyonu sil
        out[:] = [q for q in out if not (q["tur"] == tur and abs(q["bas"] - bas) < 12)]

    # --- Mum formasyonları ---
    for i in range(1, n):
        govde, aralik = abs(c[i] - o[i]), h[i] - l[i]
        if aralik == 0 or govde == 0 or np.isnan(s20[i]):
            continue
        alt, ust = min(o[i], c[i]) - l[i], h[i] - max(o[i], c[i])
        if alt >= 2 * govde and ust <= 0.5 * govde and c[i] < s20[i]:
            ekle("Çekiç", 1, i, i, "isaret", (i, l[i]))
        if ust >= 2 * govde and alt <= 0.5 * govde and c[i] > s20[i]:
            ekle("Kayan yıldız", -1, i, i, "isaret", (i, h[i]))
        if c[i - 1] < o[i - 1] and c[i] > o[i] and o[i] <= c[i - 1] and c[i] >= o[i - 1]:
            ekle("Yutan boğa", 1, i, i, "isaret", (i, l[i]))
        if c[i - 1] > o[i - 1] and c[i] < o[i] and o[i] >= c[i - 1] and c[i] <= o[i - 1]:
            ekle("Yutan ayı", -1, i, i, "isaret", (i, h[i]))

    # --- Hareketli ortalama kesişimleri ---
    for a, b, ad in (("SMA20", "SMA50", "SMA20/50"), ("SMA50", "SMA200", "SMA50/200")):
        fark = (d[a] - d[b]).values
        for i in range(1, n):
            if np.isnan(fark[i]) or np.isnan(fark[i - 1]):
                continue
            if fark[i - 1] <= 0 < fark[i]:
                ekle(f"Altın kesişim {ad}", 1, i, i, "isaret", (i, c[i]))
            if fark[i - 1] >= 0 > fark[i]:
                ekle(f"Ölüm kesişimi {ad}", -1, i, i, "isaret", (i, c[i]))

    # --- 20 bar kırılımı (ölçülü hareket hedefi) ---
    yuk = d.High.rolling(20).max().shift().values
    dus = d.Low.rolling(20).min().shift().values
    for i in range(21, n):
        if np.isnan(yuk[i]):
            continue
        yuks = yuk[i] - dus[i]
        if c[i] > yuk[i] and not c[i - 1] > yuk[i - 1]:
            ekle("Direnç kırılımı", 1, i - 20, i, "figur", (i, c[i]),
                 [[(i - 20, yuk[i]), (i, yuk[i])]], yuk[i] + yuks)
        if c[i] < dus[i] and not c[i - 1] < dus[i - 1]:
            ekle("Destek kırılımı", -1, i - 20, i, "figur", (i, c[i]),
                 [[(i - 20, dus[i]), (i, dus[i])]], dus[i] - yuks)

    # --- Pivotlar ---
    ph = d.High.rolling(2 * w + 1, center=True).max().values == h
    pl = d.Low.rolling(2 * w + 1, center=True).min().values == l
    th = [i for i in np.where(ph)[0] if w <= i < n - w]
    tl = [i for i in np.where(pl)[0] if w <= i < n - w]

    # --- Çift tepe / çift dip ---
    for k in range(1, len(th)):
        a, b = th[k - 1], th[k]
        if b - a >= 5 and abs(h[a] - h[b]) / h[a] < 0.015:
            boyun = l[a:b + 1].min()
            if boyun < min(h[a], h[b]) * 0.98:
                son = min(b + w, n - 1)
                ekle("Çift tepe", -1, a, son, "figur", (b, h[b]),
                     [[(a, h[a]), (b, h[b])], [(a, boyun), (son + 3, boyun)]],
                     boyun - ((h[a] + h[b]) / 2 - boyun), etk=[(a, h[a], "Tepe 1"), (b, h[b], "Tepe 2")])
    for k in range(1, len(tl)):
        a, b = tl[k - 1], tl[k]
        if b - a >= 5 and abs(l[a] - l[b]) / l[a] < 0.015:
            boyun = h[a:b + 1].max()
            if boyun > max(l[a], l[b]) * 1.02:
                son = min(b + w, n - 1)
                ekle("Çift dip", 1, a, son, "figur", (b, l[b]),
                     [[(a, l[a]), (b, l[b])], [(a, boyun), (son + 3, boyun)]],
                     boyun + (boyun - (l[a] + l[b]) / 2), etk=[(a, l[a], "Dip 1"), (b, l[b], "Dip 2")])

    # --- Üçlü dip / üçlü tepe ---
    for k in range(2, len(tl)):
        a, b, e = tl[k - 2], tl[k - 1], tl[k]
        dips = [l[a], l[b], l[e]]
        if max(dips) / min(dips) - 1 < 0.015 and e - a >= 12:
            p1, p2 = a + int(np.argmax(h[a:b + 1])), b + int(np.argmax(h[b:e + 1]))
            boyun = max(h[p1], h[p2])
            if boyun > np.mean(dips) * 1.02:
                son = min(e + w, n - 1)
                out[:] = [q for q in out if not (q["tur"] == "Çift dip" and q["bas"] >= a - 2 and q["son"] <= e + w + 2)]
                tekrar_sil("Üçlü dip", a)
                ekle("Üçlü dip", 1, a, son, "figur", (e, l[e]),
                     [[(a, l[a]), (p1, h[p1]), (b, l[b]), (p2, h[p2]), (e, l[e])], [(a, boyun), (son + 3, boyun)]],
                     boyun + (boyun - np.mean(dips)), etk=[(a, l[a], "Dip 1"), (b, l[b], "Dip 2"), (e, l[e], "Dip 3")])
    for k in range(2, len(th)):
        a, b, e = th[k - 2], th[k - 1], th[k]
        zirve = [h[a], h[b], h[e]]
        if max(zirve) / min(zirve) - 1 < 0.015 and e - a >= 12:
            t1, t2 = a + int(np.argmin(l[a:b + 1])), b + int(np.argmin(l[b:e + 1]))
            boyun = min(l[t1], l[t2])
            if boyun < np.mean(zirve) * 0.98:
                son = min(e + w, n - 1)
                out[:] = [q for q in out if not (q["tur"] == "Çift tepe" and q["bas"] >= a - 2 and q["son"] <= e + w + 2)]
                tekrar_sil("Üçlü tepe", a)
                ekle("Üçlü tepe", -1, a, son, "figur", (e, h[e]),
                     [[(a, h[a]), (t1, l[t1]), (b, h[b]), (t2, l[t2]), (e, h[e])], [(a, boyun), (son + 3, boyun)]],
                     boyun - (np.mean(zirve) - boyun), etk=[(a, h[a], "Tepe 1"), (b, h[b], "Tepe 2"), (e, h[e], "Tepe 3")])

    # --- Omuz-baş-omuz / ters ---
    for k in range(2, len(th)):
        a, b, e = th[k - 2], th[k - 1], th[k]
        if h[b] > h[a] * 1.015 and h[b] > h[e] * 1.015 and abs(h[a] - h[e]) / h[a] < 0.04:
            t1 = a + int(np.argmin(l[a:b + 1]))
            t2 = b + int(np.argmin(l[b:e + 1]))
            if t2 == t1:
                continue
            egim = (l[t2] - l[t1]) / (t2 - t1)
            boyun = lambda i: l[t1] + egim * (i - t1)
            son = min(e + w, n - 1)
            ekle("Omuz-baş-omuz", -1, a, son, "figur", (e, h[e]),
                 [[(a, h[a]), (t1, l[t1]), (b, h[b]), (t2, l[t2]), (e, h[e])],
                  [(t1, boyun(t1)), (son + 3, boyun(son + 3))]],
                 boyun(son) - (h[b] - boyun(b)),
                 etk=[(a, h[a], "Sol omuz"), (b, h[b], "Baş"), (e, h[e], "Sağ omuz")])
    for k in range(2, len(tl)):
        a, b, e = tl[k - 2], tl[k - 1], tl[k]
        if l[b] < l[a] * 0.985 and l[b] < l[e] * 0.985 and abs(l[a] - l[e]) / l[a] < 0.04:
            t1 = a + int(np.argmax(h[a:b + 1]))
            t2 = b + int(np.argmax(h[b:e + 1]))
            if t2 == t1:
                continue
            egim = (h[t2] - h[t1]) / (t2 - t1)
            boyun = lambda i: h[t1] + egim * (i - t1)
            son = min(e + w, n - 1)
            ekle("Ters omuz-baş-omuz", 1, a, son, "figur", (e, l[e]),
                 [[(a, l[a]), (t1, h[t1]), (b, l[b]), (t2, h[t2]), (e, l[e])],
                  [(t1, boyun(t1)), (son + 3, boyun(son + 3))]],
                 boyun(son) + (boyun(b) - l[b]),
                 etk=[(a, l[a], "Sol omuz"), (b, l[b], "Baş"), (e, l[e], "Sağ omuz")])

    # --- Trend çizgileri ve trend kırılımları ---
    def trend_hat(pivs, deger, yukari):
        bulunan = 0
        for k in range(len(pivs) - 1, 0, -1):
            a, b = pivs[k - 1], pivs[k]
            if b - a < 8:
                continue
            if (yukari and deger[b] <= deger[a]) or (not yukari and deger[b] >= deger[a]):
                continue
            egim = (deger[b] - deger[a]) / (b - a)
            hat = lambda i, a=a, egim=egim, y0=deger[a]: y0 + egim * (i - a)
            kir = None
            for i in range(b + w + 1, n):
                if (yukari and c[i] < hat(i)) or (not yukari and c[i] > hat(i)):
                    kir = i
                    break
            if kir is None:
                ekle("Yükselen trend çizgisi" if yukari else "Düşen trend çizgisi", 1 if yukari else -1,
                     a, n - 1, "trend", None, [[(a, hat(a)), (n + 10, hat(n + 10))]], grp="trend")
            else:
                ekle("Yükselen trend çizgisi kırıldı ↓" if yukari else "Düşen trend çizgisi kırıldı ↑",
                     -1 if yukari else 1, a, kir, "figur", (kir, c[kir]),
                     [[(a, hat(a)), (kir + 3, hat(kir + 3))]], grp="trend")
            bulunan += 1
            if bulunan == 2:
                break

    trend_hat(th, h, False)
    trend_hat(tl, l, True)

    # --- Üçgen ve kanallar ---
    EPS = 0.004
    atr = d.ATR.values
    for k in range(1, len(th)):
        a1, a2 = th[k - 1], th[k]
        span = a2 - a1
        if span < 6 or span > 80:
            continue
        lo = [i for i in tl if a1 - span // 2 <= i <= a2 + span // 2]
        if len(lo) < 2 or lo[-1] - lo[0] < 6:
            continue
        b1, b2 = lo[0], lo[-1]
        ust = lambda i, a1=a1, a2=a2: h[a1] + (h[a2] - h[a1]) / (a2 - a1) * (i - a1)
        alt = lambda i, b1=b1, b2=b2: l[b1] + (l[b2] - l[b1]) / (b2 - b1) * (i - b1)
        bas = min(a1, b1)
        son = min(max(a2, b2) + w, n - 1)
        yuks = ust(bas) - alt(bas)
        if ust(bas) <= alt(bas) or ust(son) <= alt(son) or yuks < 2 * (atr[bas] if not np.isnan(atr[bas]) else 0):
            continue
        dh, dl = (h[a2] - h[a1]) / h[a1], (l[b2] - l[b1]) / l[b1]
        sh, sl = dh / (a2 - a1), dl / (b2 - b1)
        if abs(dh) <= EPS and dl > EPS:
            ad, yon0 = "Yükselen üçgen", 1
        elif abs(dl) <= EPS and dh < -EPS:
            ad, yon0 = "Alçalan üçgen", -1
        elif dh < -EPS and dl > EPS:
            ad, yon0 = "Simetrik üçgen", 0
        elif abs(dh) <= EPS and abs(dl) <= EPS:
            ad, yon0 = "Yatay kanal", 0
        elif sh * sl > 0 and abs(sh - sl) <= 0.35 * max(abs(sh), abs(sl)):
            ad, yon0 = ("Yükselen kanal" if sh > 0 else "Alçalan kanal"), 0
        else:
            continue
        ucgen = "üçgen" in ad
        brk, kb = 0, None
        for i in range(son + 1, n):
            if c[i] > ust(i):
                brk, kb = 1, i
                break
            if c[i] < alt(i):
                brk, kb = -1, i
                break
        if brk:
            ref = yuks if ucgen else ust(kb) - alt(kb)
            hedef = ust(kb) + ref if brk > 0 else alt(kb) - ref
            yon, son2, isaret = brk, kb, (kb, c[kb])
            etiket = ad + (" ↑ kırılım" if brk > 0 else " ↓ kırılım")
        else:
            hedef = None
            if ucgen and yon0 > 0:
                hedef = ust(son) + yuks
            elif ucgen and yon0 < 0:
                hedef = alt(son) - yuks
            yon, son2, isaret, etiket = yon0, son, (a2, h[a2]), ad
        xe = son2 + 4
        tekrar_sil(ad, bas)
        ekle(etiket, yon, bas, son2, "figur", isaret,
             [[(a1, h[a1]), (xe, ust(xe))], [(b1, l[b1]), (xe, alt(xe))]], hedef, grp="geo", tur=ad)

    # --- Bayrak (güçlü hareket + kısa ters yönlü sıkışma) ---
    i = max(30, n - 400)
    while i < n:
        atla = 1
        for L in (8, 12, 16):
            s0 = i - L
            if s0 - 10 < 0 or np.isnan(atr[s0]):
                continue
            direk = c[s0] - c[s0 - 10]
            if abs(direk) < 5 * atr[s0]:
                continue
            yon = 1 if direk > 0 else -1
            drift = c[i] - c[s0]
            if h[s0:i + 1].max() - l[s0:i + 1].min() > 0.6 * abs(direk) or drift * yon > 0.1 * abs(direk) \
                    or drift * yon < -0.5 * abs(direk):
                continue
            x = np.arange(s0, i + 1)
            pu, pa = np.polyfit(x, h[s0:i + 1], 1), np.polyfit(x, l[s0:i + 1], 1)
            pu[1] += (h[s0:i + 1] - np.polyval(pu, x)).max()
            pa[1] += (l[s0:i + 1] - np.polyval(pa, x)).min()
            ust = lambda j, pu=pu: float(np.polyval(pu, j))
            alt = lambda j, pa=pa: float(np.polyval(pa, j))
            kb, bozuk = None, False
            for j in range(i + 1, n):
                if c[j] > ust(j):
                    kb, bozuk = (j, False) if yon > 0 else (None, True)
                    break
                if c[j] < alt(j):
                    kb, bozuk = (j, False) if yon < 0 else (None, True)
                    break
            if bozuk:
                continue
            ref = abs(direk)
            ad = "Boğa bayrağı" if yon > 0 else "Ayı bayrağı"
            if kb:
                son2, hedef, isaret = kb, (ust(kb) + ref if yon > 0 else alt(kb) - ref), (kb, c[kb])
                etiket = ad + " (kırılım)"
            else:
                son2, hedef, isaret = i, (ust(i) + ref if yon > 0 else alt(i) - ref), (i, c[i])
                etiket = ad
            xe = son2 + 3
            tekrar_sil("Bayrak", s0 - 10)
            ekle(etiket, yon, s0 - 10, son2, "figur", isaret,
                 [[(s0 - 10, c[s0 - 10]), (s0, c[s0])], [(s0, ust(s0)), (xe, ust(xe))], [(s0, alt(s0)), (xe, alt(xe))]],
                 hedef, grp="geo", tur="Bayrak")
            atla = L
            break
        i += atla

    # Durum: hedefe ulaştı mı, formasyon bozuldu mu, yoksa sürüyor mu?
    for p in out:
        p["durum"] = "devam"
        if p["hedef"] is None or p["yon"] == 0 or p["son"] + 1 >= n:
            continue
        k0, yon = p["son"] + 1, p["yon"]
        if p["grp"] == "kirilim" and p["cizgiler"]:
            stop = p["cizgiler"][0][0][1]  # kırılan seviyenin geri kaybı = başarısız kırılım
        else:
            stop = l[p["bas"]:p["son"] + 1].min() if yon > 0 else h[p["bas"]:p["son"] + 1].max()
        hj = np.where((h[k0:] >= p["hedef"]) if yon > 0 else (l[k0:] <= p["hedef"]))[0]
        sj = np.where((c[k0:] < stop) if yon > 0 else (c[k0:] > stop))[0]
        ht, st_ = (hj[0] if len(hj) else None), (sj[0] if len(sj) else None)
        if ht is not None and (st_ is None or ht <= st_):
            p["durum"] = "ulasti"
        elif st_ is not None:
            p["durum"] = "basarisiz"
        p["ulasti"] = p["durum"] == "ulasti"
    return sorted(out, key=lambda p: p["son"])


def sinyal(d, des):
    s, nedenler, puan = d.iloc[-1], [], 0.0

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
    for p in des:
        if p["tip"] != "trend" and p["yon"] != 0 and p["son"] >= len(d) - 5:
            ekle(1.5 * p["yon"], f"Formasyon: {p['ad']}")

    karar = ("GÜÇLÜ AL" if puan >= 3 else "AL" if puan >= 1.5 else
             "GÜÇLÜ SAT" if puan <= -3 else "SAT" if puan <= -1.5 else "BEKLE")
    return karar, puan, nedenler


ACC = "#3b4cca"  # formasyon rengi (Investing benzeri mavi)
KUTU = ("üçgen", "kanal")


def rgba(hx, a):
    return f"rgba({int(hx[1:3], 16)},{int(hx[3:5], 16)},{int(hx[5:7], 16)},{a})"


def alan(p):
    cz = p["cizgiler"]
    if p["tur"] == "Bayrak":
        return cz[1] + cz[2][::-1]
    if len(cz) >= 2 and (p["tur"] in ("Çift tepe", "Çift dip", "Üçlü tepe", "Üçlü dip", "Omuz-baş-omuz", "Ters omuz-baş-omuz")
                         or any(k in p["tur"] for k in KUTU)):
        return cz[0] + cz[1][::-1]
    return None


CAPRAZ_JS = """
<script>
(function () {
  var TOKEN = String(Math.random());
  var P, doc;
  try { P = window.parent; doc = P.document; doc.body; } catch (e) { return; }

  // ---------- Stil ve tam ekran düğmesi ----------
  var css = doc.getElementById('xh-css');
  if (!css) { css = doc.createElement('style'); css.id = 'xh-css'; doc.head.appendChild(css); }
  css.textContent =
    '.js-plotly-plot{touch-action:pan-y;}' +
    'body.xh-tam header[data-testid="stHeader"]{display:none!important;}' +
    'body.xh-tam [data-testid="stSidebar"]{display:none!important;}' +
    'body.xh-tam [data-testid="stMainBlockContainer"],body.xh-tam .block-container{padding:0.5rem 0.75rem!important;max-width:100%!important;}' +
    '#xh-tam-btn{position:fixed;top:68px;right:16px;z-index:100000;background:#131722;color:#fff;border:0;' +
    'border-radius:6px;padding:6px 10px;font:600 12px sans-serif;cursor:pointer;opacity:.9;box-shadow:0 1px 4px rgba(0,0,0,.4);}' +
    'body.xh-tam #xh-tam-btn{top:10px;}';
  var btn = doc.getElementById('xh-tam-btn');
  if (!btn) { btn = doc.createElement('button'); btn.id = 'xh-tam-btn'; doc.body.appendChild(btn); }
  btn.textContent = doc.body.classList.contains('xh-tam') ? '\u2715 Kapat' : '\u2922 Tam ekran';
  function boyutla() { setTimeout(function () { try { P.dispatchEvent(new P.Event('resize')); } catch (e) {} }, 250); }
  btn.onclick = function () {
    var ac = !doc.body.classList.contains('xh-tam');
    doc.body.classList.toggle('xh-tam', ac);
    btn.textContent = ac ? '\u2715 Kapat' : '\u2922 Tam ekran';
    try {
      if (ac && doc.documentElement.requestFullscreen) doc.documentElement.requestFullscreen();
      if (!ac && doc.fullscreenElement && doc.exitFullscreen) doc.exitFullscreen();
    } catch (e) {}
    boyutla();
  };
  doc.onfullscreenchange = function () {
    if (!doc.fullscreenElement && doc.body.classList.contains('xh-tam')) {
      doc.body.classList.remove('xh-tam'); btn.textContent = '\u2922 Tam ekran'; boyutla();
    }
  };

  // ---------- Grafik dışına tıklayınca formasyon seçimini kaldır ----------
  function kaldirDugmesi() {
    var l = doc.querySelectorAll('button');
    for (var i = 0; i < l.length; i++) if ((l[i].textContent || '').indexOf('Seçimi kaldır') >= 0) return l[i];
    return null;
  }
  if (doc._xhClick) doc.removeEventListener('click', doc._xhClick, true);
  doc._xhClick = function (ev) {
    try {
      var t = ev.target;
      if (t.closest && (t.closest('.js-plotly-plot') || t.closest('[data-testid="stAlert"]') || t.closest('#xh-tam-btn'))) return;
      var k = kaldirDugmesi();
      if (!k || k.contains(t)) return;
      var gd = doc.querySelector('.js-plotly-plot');
      if (gd && gd.emit) gd.emit('plotly_deselect');
      setTimeout(function () { var k2 = kaldirDugmesi(); if (k2) k2.click(); }, 500);
    } catch (e) {}
  };
  doc.addEventListener('click', doc._xhClick, true);

  // ---------- Fare etiketleri ----------
  function etiket(gd, ad) {
    var el = gd.querySelector('.xh-' + ad);
    if (!el) {
      el = doc.createElement('div');
      el.className = 'xh-' + ad;
      el.style.cssText = 'position:absolute;z-index:1000;pointer-events:none;display:none;background:#131722;' +
        'color:#fff;font:600 12px/1.2 sans-serif;padding:3px 7px;border-radius:3px;white-space:nowrap;' +
        'box-shadow:0 1px 4px rgba(0,0,0,.35)';
      gd.appendChild(el);
    }
    return el;
  }

  function fareBaglan(gd) {
    if (gd._xhMove) {
      gd.removeEventListener('mousemove', gd._xhMove);
      gd.removeEventListener('mouseleave', gd._xhHide);
    }
    function gizle() {
      ['p', 't'].forEach(function (k) { var e = gd.querySelector('.xh-' + k); if (e) e.style.display = 'none'; });
    }
    function hareket(ev) {
      try {
        var fl = gd._fullLayout;
        if (!fl || !fl.xaxis || !fl.yaxis) return;
        var drags = Array.prototype.slice.call(gd.querySelectorAll('.nsewdrag'));
        if (!drags.length) return;
        var g = gd.getBoundingClientRect(), hit = -1, r, alt = 0, i;
        for (i = 0; i < drags.length; i++) {
          r = drags[i].getBoundingClientRect();
          alt = Math.max(alt, r.bottom);
          if (hit < 0 && ev.clientX >= r.left && ev.clientX <= r.right && ev.clientY >= r.top && ev.clientY <= r.bottom) hit = i;
        }
        if (hit < 0) { gizle(); return; }
        r = drags[hit].getBoundingClientRect();
        var meta = (gd.layout && gd.layout.meta) || {};
        var dec = meta.dec == null ? 2 : meta.dec;

        var pe = etiket(gd, 'p');
        if (hit === 0) {
          var fiyat = fl.yaxis.p2c(ev.clientY - r.top);
          pe.textContent = Number(fiyat).toLocaleString('tr-TR', { minimumFractionDigits: dec, maximumFractionDigits: dec });
          pe.style.display = 'block';
          pe.style.left = (drags[0].getBoundingClientRect().right - g.left + 3) + 'px';
          pe.style.top = (ev.clientY - g.top - pe.offsetHeight / 2) + 'px';
        } else { pe.style.display = 'none'; }

        var te = etiket(gd, 't');
        var xi = Math.round(fl.xaxis.p2c(ev.clientX - r.left));
        var z = meta.zaman || [], k = xi - (meta.x0 || 0), metin = '';
        if (k >= 0 && k < z.length) metin = z[k];
        else if (k >= z.length && z.length) metin = 'ileri +' + (k - z.length + 1) + ' bar';
        if (metin) {
          te.textContent = metin;
          te.style.display = 'block';
          te.style.left = (ev.clientX - g.left - te.offsetWidth / 2) + 'px';
          te.style.top = (alt - g.top + 3) + 'px';
        } else { te.style.display = 'none'; }
      } catch (e) {}
    }
    gd._xhMove = hareket; gd._xhHide = gizle;
    gd.addEventListener('mousemove', hareket);
    gd.addEventListener('mouseleave', gizle);
  }

  // ---------- İki parmakla yakınlaştır / uzaklaştır ----------
  function dokunBaglan(gd) {
    if (gd._xhT) {
      gd.removeEventListener('touchstart', gd._xhT.b, true);
      gd.removeEventListener('touchmove', gd._xhT.o, true);
      gd.removeEventListener('touchend', gd._xhT.e, true);
      gd.removeEventListener('touchcancel', gd._xhT.e, true);
    }
    var son = 0;
    function mesafe(t) { return Math.sqrt(Math.pow(t[0].clientX - t[1].clientX, 2) + Math.pow(t[0].clientY - t[1].clientY, 2)); }
    function basla(ev) { if (ev.touches.length === 2) { son = mesafe(ev.touches); ev.stopPropagation(); } }
    function oynat(ev) {
      if (ev.touches.length !== 2) return;
      ev.preventDefault(); ev.stopPropagation();
      var d = mesafe(ev.touches);
      if (!son) { son = d; return; }
      var cx = (ev.touches[0].clientX + ev.touches[1].clientX) / 2, cy = (ev.touches[0].clientY + ev.touches[1].clientY) / 2;
      var drags = gd.querySelectorAll('.nsewdrag'), el = drags[0], i, r;
      for (i = 0; i < drags.length; i++) {
        r = drags[i].getBoundingClientRect();
        if (cx >= r.left && cx <= r.right && cy >= r.top && cy <= r.bottom) { el = drags[i]; break; }
      }
      if (!el) return;
      var delta = Math.max(-40, Math.min(40, (son - d) * 1.2));
      el.dispatchEvent(new P.WheelEvent('wheel', { deltaY: delta, deltaMode: 0, clientX: cx, clientY: cy, bubbles: true, cancelable: true }));
      son = d;
    }
    function bitir(ev) { if (ev.touches.length < 2) son = 0; }
    gd._xhT = { b: basla, o: oynat, e: bitir };
    gd.addEventListener('touchstart', basla, { capture: true, passive: false });
    gd.addEventListener('touchmove', oynat, { capture: true, passive: false });
    gd.addEventListener('touchend', bitir, true);
    gd.addEventListener('touchcancel', bitir, true);
  }

  function tara() {
    var liste = doc.querySelectorAll('.js-plotly-plot');
    for (var i = 0; i < liste.length; i++) {
      var gd = liste[i];
      if (gd._xhTok !== TOKEN) {
        gd._xhTok = TOKEN;
        if (P.getComputedStyle(gd).position === 'static') gd.style.position = 'relative';
        fareBaglan(gd);
        dokunBaglan(gd);
      }
    }
  }
  tara();
  var bekle = null;
  if (P._xhObs) P._xhObs.disconnect();
  P._xhObs = new P.MutationObserver(function () {
    if (bekle) return;
    bekle = setTimeout(function () { bekle = null; tara(); }, 300);
  });
  P._xhObs.observe(doc.body, { childList: true, subtree: true });
})();
</script>
"""


DURUM_AD = {"devam": "Devam ediyor", "ulasti": "Hedefe ulaştı ✓", "basarisiz": "Gerçekleşmedi ✗"}

ACIKLAMA = {
    "kırılımı": "Son 20 barlık fiyat aralığının yüksekliği, kırılım yönünde ölçülür.",
    "tepe": "Boyun çizgisi aşağı kırılırsa formasyonun yüksekliği kadar düşüş beklenir.",
    "dip": "Boyun çizgisi yukarı kırılırsa formasyonun yüksekliği kadar yükseliş beklenir.",
    "omuz": "Boyun çizgisi kırılırsa baş ile boyun çizgisi arasındaki mesafe kadar hareket beklenir.",
    "üçgen": "Üçgenin en geniş yüksekliği, kırılım yönünde ölçülür.",
    "kanal": "Kanal kırılırsa kanal genişliği kadar hareket beklenir.",
    "bayrak": "Bayrak direğinin boyu, kırılım noktasından devam yönünde ölçülür.",
}


def pid_of(p):
    return f"{p['tur']}|{p['bas']}|{p['son']}"


def aciklama(p):
    ad = (p["tur"] + " " + p["ad"]).lower()
    for k, v in ACIKLAMA.items():
        if k in ad:
            return v
    return ""


def yogun(cz):
    """Çizgi üzerine her bara bir tıklanabilir nokta koyar."""
    pts = []
    for (x0, y0), (x1, y1) in zip(cz[:-1], cz[1:]):
        for t in np.linspace(0, 1, max(3, int(abs(x1 - x0))), endpoint=False):
            pts.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    pts.append(cz[-1])
    return pts


def tutamak(fig, noktalar, p, ts, metin):
    """Görünmez ama tıklanabilir/üzerine gelinebilir noktalar."""
    sabit = dict(marker=dict(opacity=0.01))
    fig.add_trace(go.Scatter(
        x=[ts(i) for i, _ in noktalar], y=[y for _, y in noktalar], mode="markers",
        marker=dict(size=14, opacity=0.01, color=ACC), customdata=[pid_of(p)] * len(noktalar),
        hovertemplate=(f"<b>{p['ad']}</b><br>"
                       + ("Yükseliş 🟢" if p["yon"] > 0 else "Düşüş 🔴" if p["yon"] < 0 else "Nötr 🟠")
                       + f" · {DURUM_AD[p['durum']]}<br>"
                       + (f"Hedef: {fmt(p['hedef'])}" if p["hedef"] is not None else "Hedef: kırılım bekleniyor")
                       + "<br><i>Tıkla: çizgileri vurgula, ayrıntıyı aç</i><extra></extra>"),
        showlegend=False, selected=sabit, unselected=sabit), 1, 1)


def secili_pid():
    try:
        pts = st.session_state["grafik_secim"]["selection"]["points"]
    except Exception:
        return None
    if not pts:
        st.session_state.pop("yoksay", None)
    for pt in pts:
        v = pt.get("customdata")
        if isinstance(v, (list, tuple)):
            v = v[0] if v else None
        if isinstance(v, str) and v != st.session_state.get("yoksay"):
            return v
    return None


def grafik(d, des, ayar, anahtar):
    n = len(d)
    zemin, yazi, izgara = ("#131722", "#d1d4dc", "#232838") if ayar["koyu"] else ("#ffffff", "#131722", "#eceff3")

    def ts(i):  # grafik takvim yerine bar sırasını kullanır; piyasa kapalıyken boşluk oluşmaz
        return i

    g = d.iloc[-GORUNUR:]
    xg = np.arange(n - len(g), n)
    vd = ayar.get("vade", "")
    hb, tb = (("%d.%m.%Y", "%d.%m.%y") if vd in ("Günlük", "Haftalık") else ("%b %Y", "%b %Y") if vd == "Aylık"
              else ("%d.%m.%Y %H:%M", "%d.%m %H:%M"))
    zg = [t.strftime(hb) for t in g.index]
    metin = [f"{z}<br>A {fmt(o_)}  Y {fmt(h_)}  D {fmt(l_)}  K {fmt(c_)}"
             for z, o_, h_, l_, c_ in zip(zg, g.Open, g.High, g.Low, g.Close)]

    def ht(ad):
        return dict(customdata=zg, hovertemplate=f"%{{customdata}}<br>%{{y:,.2f}}<extra>{ad}</extra>")

    alt = [k for k in ("rsi", "macd") if ayar[k]]
    sat = {k: 2 + i for i, k in enumerate(alt)}
    fig = make_subplots(rows=1 + len(alt), cols=1, shared_xaxes=True,
                        row_heights=[1 - 0.16 * len(alt)] + [0.16] * len(alt), vertical_spacing=0.02)
    yr = float(g.High.max() - g.Low.min())
    fig.add_trace(go.Candlestick(x=xg, open=g.Open, high=g.High, low=g.Low, close=g.Close, name="Fiyat", text=metin, hoverinfo="text",
                                 increasing_line_color="#26a69a", increasing_fillcolor="#26a69a",
                                 decreasing_line_color="#ef5350", decreasing_fillcolor="#ef5350"), 1, 1)
    if ayar["ma"]:
        for ad, renk in (("SMA20", "#f5a623"), ("SMA50", "#2962ff"), ("SMA200", "#9b59b6")):
            fig.add_trace(go.Scatter(x=xg, y=g[ad], name=ad, line=dict(width=1.2, color=renk), **ht(ad)), 1, 1)
    if ayar["bb"]:
        for ad in ("BB_UST", "BB_ALT"):
            fig.add_trace(go.Scatter(x=xg, y=g[ad], name="Bollinger", legendgroup="bb", showlegend=(ad == "BB_UST"),
                                     line=dict(width=0.8, dash="dot", color="gray"), **ht("Bollinger")), 1, 1)

    bas = n - GORUNUR
    gorunen = [p for p in des if p["son"] >= bas]

    if ayar["isaret"]:
        for yon, sembol, renk in ((1, "triangle-up", "#16a34a"), (-1, "triangle-down", "#dc2626")):
            ls = [p for p in gorunen if p["tip"] == "isaret" and p["yon"] == yon]
            if ls:
                fig.add_trace(go.Scatter(
                    x=[ts(p["isaret"][0]) for p in ls], y=[p["isaret"][1] for p in ls], mode="markers",
                    marker=dict(symbol=sembol, size=11, color=renk, line=dict(width=1, color="white")),
                    text=[p["ad"] for p in ls], hoverinfo="text+x",
                    name="Mum/kesişim " + ("(yükseliş)" if yon > 0 else "(düşüş)")), 1, 1)

    if ayar["trend"]:
        ilk_t = True
        for p in [q for q in gorunen if q["tip"] == "trend"]:
            cz = p["cizgiler"][0]
            fig.add_trace(go.Scatter(x=[ts(i) for i, _ in cz], y=[y for _, y in cz], mode="lines",
                                     line=dict(color="#16a34a" if p["yon"] > 0 else "#dc2626", width=1.6),
                                     text=p["ad"], hoverinfo="text", legendgroup="trend", name="Trend çizgileri",
                                     showlegend=ilk_t), 1, 1)
            ilk_t = False

    fg = [p for p in gorunen if p["tip"] == "figur" and ayar["fil"][p["durum"]]]
    figurler = sorted([p for p in fg if p["grp"] == "geo"][-4:] + [p for p in fg if p["grp"] == "kirilim"][-3:]
                      + [p for p in fg if p["grp"] == "trend"][-2:], key=lambda p: p["son"])
    ilk_f = ilk_h = True
    for p in figurler:
        ak = pid_of(p) == ayar.get("sec")  # tıklanan formasyon
        if ayar["figur"]:
            pg = alan(p)
            if pg:
                fig.add_trace(go.Scatter(x=[ts(i) for i, _ in pg], y=[y for _, y in pg], mode="lines", fill="toself",
                                         fillcolor=rgba(ACC, 0.28 if ak else 0.12), line=dict(width=0), hoverinfo="skip",
                                         legendgroup="figur", showlegend=False), 1, 1)
            for k, cz in enumerate(p["cizgiler"]):
                nokta = k == 1 and (len(p["cizgiler"][0]) >= 3 or p["tur"] in ("Çift tepe", "Çift dip"))
                fig.add_trace(go.Scatter(x=[ts(i) for i, _ in cz], y=[y for _, y in cz], mode="lines",
                                         line=dict(color=ACC, width=8 if ak else 4, dash="dot" if nokta else "solid"),
                                         hoverinfo="skip", legendgroup="figur", name="Formasyonlar", showlegend=ilk_f), 1, 1)
                ilk_f = False
        if ayar["hedef"] and p["hedef"] is not None:
            uzun = max(15, p["son"] - p["bas"])
            hr = "#9ca3af" if p["durum"] != "devam" else ACC
            ref = float(d.Close.iloc[min(p["son"], n - 1)])
            fig.add_trace(go.Scatter(x=[ts(p["son"]), ts(p["son"]), ts(p["son"] + uzun)], y=[ref, p["hedef"], p["hedef"]],
                                     mode="lines", line=dict(color=hr, width=4 if ak else 1.6, dash="dot"), hoverinfo="skip",
                                     legendgroup="hedef", name="Hedefler", showlegend=ilk_h), 1, 1)
            ilk_h = False
            fig.add_annotation(x=ts(p["son"] + uzun), y=p["hedef"], xref="x", yref="y", showarrow=False, xanchor="right",
                               yshift=14 if p["yon"] >= 0 else -14, bgcolor=hr, borderpad=3, font=dict(color="white", size=11),
                               text=f"{'✓ ' if p['durum'] == 'ulasti' else '✗ ' if p['durum'] == 'basarisiz' else ''}Hedef {fmt(p['hedef'])} {'▲' if p['yon'] > 0 else '▼' if p['yon'] < 0 else ''}")

    # Tıklanabilir alanlar: formasyon çizgileri ve hedef çizgisi
    for p in figurler:
        if ayar["figur"]:
            for cz in p["cizgiler"]:
                tutamak(fig, yogun(cz), p, ts, "Formasyon çizgisi")
        if ayar["hedef"] and p["hedef"] is not None:
            uzun = max(15, p["son"] - p["bas"])
            ref = float(d.Close.iloc[min(p["son"], n - 1)])
            tutamak(fig, yogun([(p["son"], ref), (p["son"], p["hedef"]), (p["son"] + uzun, p["hedef"])]), p, ts,
                    f"Hedef {fmt(p['hedef'])}")

    # Güncel fiyat çizgisi ve etiketi
    son_f = float(d.Close.iloc[-1])
    renk_f = "#26a69a" if son_f >= float(d.Open.iloc[-1]) else "#ef5350"
    fig.add_hline(y=son_f, line_dash="dot", line_color=renk_f, line_width=1, row=1, col=1)
    fig.add_annotation(xref="paper", yref="y", x=1, y=son_f, text=f"{fmt(son_f)}", showarrow=False, xanchor="left",
                       bgcolor=renk_f, borderpad=3, font=dict(color="white", size=12))

    if ayar["rsi"]:
        fig.add_trace(go.Scatter(x=xg, y=g.RSI, name="RSI", line=dict(color="#e67e22", width=1.4), **ht("RSI")), sat["rsi"], 1)
        fig.add_hline(y=70, line_dash="dot", line_color="#ef5350", row=sat["rsi"], col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#26a69a", row=sat["rsi"], col=1)
        fig.update_yaxes(title_text="RSI", row=sat["rsi"], col=1)
    if ayar["macd"]:
        fig.add_trace(go.Bar(x=xg, y=g.HIST, name="Histogram", marker_color=np.where(g.HIST >= 0, "#26a69a", "#ef5350"),
                             **ht("Histogram")), sat["macd"], 1)
        fig.add_trace(go.Scatter(x=xg, y=g.MACD, name="MACD", line=dict(color="#2962ff", width=1.2), **ht("MACD")), sat["macd"], 1)
        fig.add_trace(go.Scatter(x=xg, y=g.SINYAL, name="Sinyal", line=dict(color="#f5a623", width=1.2), **ht("Sinyal")), sat["macd"], 1)
        fig.update_yaxes(title_text="MACD", row=sat["macd"], col=1)

    pos = list(range(max(bas, 0), n, max(1, GORUNUR // 8)))
    fig.update_xaxes(tickmode="array", tickvals=pos, ticktext=[d.index[i].strftime(tb) for i in pos],
                     rangeslider_visible=False, range=[ts(max(bas, 0)) - 1, ts(n + 25)],
                     showgrid=True, gridcolor=izgara, showspikes=True, spikemode="across", spikethickness=1,
                     spikedash="dot", spikecolor="#9ca3af", spikesnap="cursor")
    fig.update_yaxes(side="right", showgrid=True, gridcolor=izgara, showspikes=True, spikemode="across",
                     spikethickness=1, spikedash="dot", spikecolor="#9ca3af")
    fig.add_shape(type="rect", xref="paper", yref="paper", x0=0, y0=0, x1=1, y1=1, layer="above",
                  fillcolor="rgba(0,0,0,0)", line=dict(color="#dc2626", width=4))
    fig.update_layout(meta=dict(zaman=zg, x0=int(xg[0]), dec=4 if abs(son_f) < 10 else 2), height=860, margin=dict(l=10, r=80, t=46, b=10), uirevision=anahtar, dragmode="pan",
                      paper_bgcolor=zemin, plot_bgcolor=zemin, font=dict(color=yazi), hovermode="closest", hoverdistance=25, clickmode="event+select",
                      legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0, bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
                      newshape=dict(line=dict(color=ACC, width=2)))
    return fig


# ------------------------------------------------------------------ ARAYÜZ (hepsi grafiğin üstünde)
st.markdown("#### 📈 Piyasa Takip")
grup = st.radio("Grup", list(GRUPLAR), horizontal=True, label_visibility="collapsed", key="grup")
secim = st.radio("Varlık", list(GRUPLAR[grup]), horizontal=True, label_visibility="collapsed", key=f"varlik_{grup}")
vade = st.radio("Zaman dilimi", list(TF), index=3, horizontal=True, label_visibility="collapsed", key="vade")

r1 = st.columns([1, 1, 1.1, 1.4, 1.2, 1.4, 1.5])
ayar = {
    "figur": r1[0].toggle("Formasyonlar", True),
    "hedef": r1[1].toggle("Hedefler", True),
    "trend": r1[2].toggle("Trend çizgileri", True),
    "isaret": r1[3].toggle("Mum/kesişim işaretleri", True),
}
FIL = {"devam": r1[4].toggle("🔵 Devam eden", True), "ulasti": r1[5].toggle("✅ Hedefe ulaşan", False),
       "basarisiz": r1[6].toggle("❌ Gerçekleşmeyen", False)}
r2 = st.columns([1.1, 1, 1.1, 1.1, 1, 1.3])
ayar.update({
    "ma": r2[0].toggle("Hareketli ort.", True),
    "bb": r2[1].toggle("Bollinger", False),
    "rsi": r2[2].toggle("RSI paneli", False),
    "macd": r2[3].toggle("MACD paneli", False),
    "koyu": r2[4].toggle("Koyu tema", False),
})
yen = r2[5].selectbox("Yenileme", ["Kapalı", "10 sn", "15 sn", "30 sn", "60 sn"], index=3, label_visibility="collapsed")
yenile = {"Kapalı": None, "10 sn": 10, "15 sn": 15, "30 sn": 30, "60 sn": 60}[yen]


ayar["fil"] = FIL

tab1, tab2 = st.tabs(["Grafik", "Genel bakış"])


@st.fragment(run_every=yenile)
def panel():
    try:
        df = veri_al(VARLIKLAR[secim], vade)
        if len(df) < 60:
            st.error("Yeterli veri alınamadı (bu zaman diliminde veri kısıtlı olabilir).")
            return
    except Exception as e:
        st.error(f"Veri alınamadı: {e}")
        return
    d = gostergeler(df)
    des = formasyonlar(d)
    karar, puan, nedenler = sinyal(d, des)
    son, onc = d.Close.iloc[-1], d.Close.iloc[-2]
    atr = d.ATR.iloc[-1]

    m = st.columns(4)
    m[0].metric(secim, f"{fmt(son)}", f"{(son / onc - 1) * 100:+.2f}%")
    m[1].metric("Sinyal", karar, f"puan {puan:+.1f}")
    if puan != 0:
        yon = 1 if puan > 0 else -1
        m[2].metric("Örnek stop (1.5×ATR)", f"{fmt(son - yon * 1.5 * atr)}")
        m[3].metric("Örnek hedef (3×ATR)", f"{fmt(son + yon * 3 * atr)}")

    baslik = (f"<b>{secim}</b> · {vade}   A {fmt(d.Open.iloc[-1])}  Y {fmt(d.High.iloc[-1])}  "
              f"D {fmt(d.Low.iloc[-1])}  K {fmt(son)} ({(son / onc - 1) * 100:+.2f}%)")
    son_t = d.index[-1]
    yas = (pd.Timestamp.now(tz=son_t.tz) if son_t.tzinfo else pd.Timestamp.now()) - son_t
    gecik = int(yas.total_seconds() / 60) - ARALIK_DK[vade]
    st.caption(f"📡 Veri: Yahoo Finance · Son mum: {son_t:%d.%m %H:%M} · "
               + (f"⚠️ yaklaşık {gecik} dk eski (piyasa kapalı olabilir ya da veri gecikmeli)"
                  if ARALIK_DK[vade] < 1440 and gecik > 3 else "güncel ✓"))
    sayi = {k: sum(1 for q in des if q["tip"] == "figur" and q["durum"] == k and q["son"] >= len(d) - GORUNUR) for k in DURUM_AD}
    st.caption(f"Grafikteki formasyonlar: 🔵 {sayi['devam']} devam eden · ✅ {sayi['ulasti']} hedefe ulaşan · ❌ {sayi['basarisiz']} gerçekleşmeyen")
    if grup == "Rasyo":
        a_ad, b_ad = secim.split("/")
        st.caption(f"{secim} rasyosu yükselirse {a_ad.lower()} {b_ad.lower()} karşısında güçlenir. Sinyaldeki AL, rasyonun "
                   f"yükselmesi (altın lehine), SAT ise düşmesi demektir. Bu bir tek varlığı al/sat önerisi değildir.")
    sec = secili_pid()
    st.plotly_chart(grafik(d, des, dict(ayar, baslik=baslik, sec=sec, vade=vade), f"{secim}{vade}"), use_container_width=True,
                    on_select="rerun", selection_mode="points", key="grafik_secim",
                    config={"scrollZoom": True, "displaylogo": False, "responsive": True,
                            "modeBarButtonsToAdd": ["drawline", "drawopenpath", "drawrect", "drawcircle", "eraseshape"]})
    pp = next((q for q in des if pid_of(q) == sec), None) if sec else None
    if pp:
        b1, b2 = st.columns([6, 1])
        yon_t = "Yükseliş 🟢" if pp["yon"] > 0 else "Düşüş 🔴" if pp["yon"] < 0 else "Nötr 🟠"
        hedef_t = f"Hedef **{fmt(pp['hedef'])}** ({DURUM_AD[pp['durum']].lower()})" if pp["hedef"] is not None else "Hedef yok (kırılım bekleniyor)"
        b1.info(f"**{pp['ad']}** · {yon_t} · {hedef_t} · Başlangıç {d.index[pp['bas']]:%d.%m %H:%M} · "
                f"Onay {d.index[pp['son']]:%d.%m %H:%M}\n\n{aciklama(pp)}")
        if b2.button("Seçimi kaldır"):
            st.session_state["yoksay"] = sec
            st.rerun(scope="fragment")
    st.caption(f"Son güncelleme {pd.Timestamp.now():%H:%M:%S}. Lejanttaki öğelere tıklayarak da gizleyebilirsiniz.")

    a, b = st.columns(2)
    with a:
        st.subheader("Sinyal gerekçeleri")
        for x in nedenler:
            st.write(x)
    with b:
        st.subheader("Son formasyonlar")
        fg = [p for p in des if p["tip"] == "figur" and FIL[p["durum"]]][-8:][::-1]
        if fg:
            st.dataframe(pd.DataFrame(
                [(d.index[p["son"]].strftime("%d.%m %H:%M"), p["ad"], "Yükseliş 🟢" if p["yon"] > 0 else "Düşüş 🔴" if p["yon"] < 0 else "Nötr 🟠",
                  f"{fmt(p['hedef'])}" if p["hedef"] is not None else "-",
                  DURUM_AD[p["durum"]]) for p in fg],
                columns=["Zaman", "Formasyon", "Yön", "Hedef", "Durum"]), hide_index=True, use_container_width=True)
        else:
            st.write("Formasyon bulunamadı.")


with tab1:
    panel()
    components.html(CAPRAZ_JS, height=0)
    st.warning("Eğitim amaçlıdır, yatırım tavsiyesi değildir. Hedefler klasik ölçülü hareket yöntemiyle hesaplanır, garanti vermez.")

with tab2:
    if st.button("Tüm varlıkları tara"):
        satirlar = []
        with st.spinner("Taranıyor..."):
            for ad, sym in VARLIKLAR.items():
                try:
                    kv, uv = gostergeler(veri_al(sym, "1 saat")), gostergeler(veri_al(sym, "Günlük"))
                    kk, kp, _ = sinyal(kv, formasyonlar(kv))
                    uk, up_, _ = sinyal(uv, formasyonlar(uv))
                    satirlar.append((ad, f"{fmt(uv.Close.iloc[-1])}", f"{(uv.Close.iloc[-1] / uv.Close.iloc[-2] - 1) * 100:+.2f}%",
                                     f"{kk} ({kp:+.1f})", f"{uk} ({up_:+.1f})"))
                except Exception:
                    satirlar.append((ad, "-", "-", "veri yok", "veri yok"))
        st.dataframe(pd.DataFrame(satirlar, columns=["Varlık", "Fiyat", "Günlük %", "Kısa vade (1 saat)", "Uzun vade (günlük)"]),
                     hide_index=True, use_container_width=True)
