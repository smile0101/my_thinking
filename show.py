import re
from datetime import datetime, timedelta
from urllib.parse import quote
from pathlib import Path
import matplotlib.font_manager as fm
import FinanceDataReader as fdr
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import requests
import streamlit as st
from bs4 import BeautifulSoup
from matplotlib import gridspec
from scipy.signal import find_peaks

def get_korean_font_prop():
    candidate_paths = [
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
        "C:/Windows/Fonts/malgun.ttf",
    ]
    for p in candidate_paths:
        if Path(p).exists():
            fm.fontManager.addfont(p)
            return fm.FontProperties(fname=p)
    return fm.FontProperties()


KR_FONT_PROP = get_korean_font_prop()
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="chart", layout="wide")
@st.cache_data(ttl=300)
def _naver_code_to_name(code: str):
    """종목코드 → 종목명 (네이버 검색)"""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Referer": "https://m.stock.naver.com/",
    }

    try:
        api_url = f"https://m.stock.naver.com/api/json/search/searchList.json?keyword={quote(str(code))}"
        res = requests.get(api_url, headers=headers, timeout=5)
        if res.ok:
            items = (res.json().get("result") or {}).get("d") or []
            for item in items:
                item_code = str(item.get("cd") or item.get("itemCode") or "").upper()
                stock_name = item.get("nm") or item.get("stockName")
                if item_code == str(code).upper() and stock_name:
                    return str(stock_name).strip()
    except Exception:
        pass

    try:
        url = f"https://search.naver.com/search.naver?query={quote(str(code))}"
        res = requests.get(url, headers=headers, timeout=5)
        res.raise_for_status()
        soup = BeautifulSoup(res.text, "html.parser")

        for selector in [".main_pack .stk_nm", ".name_area .name", ".api_subject_bx .title"]:
            tag = soup.select_one(selector)
            if tag and tag.get_text().strip():
                return tag.get_text().strip()
    except Exception:
        pass

    return None


@st.cache_data(ttl=300)
def _naver_name_to_code(name: str):
    """종목명 → 6자리 종목코드 (네이버 증권 API 우선, 통합검색 HTML 폴백)"""
    if not name or not name.strip():
        return None

    target_name = name.strip()
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Referer": "https://m.stock.naver.com/",
    }

    try:
        api_url = f"https://m.stock.naver.com/api/json/search/searchList.json?keyword={quote(target_name)}"
        res = requests.get(api_url, headers=headers, timeout=5)
        if res.ok:
            data = res.json()
            items = (data.get("result") or {}).get("d") or []

            for item in items:
                code = item.get("cd") or item.get("itemCode")
                stock_name = item.get("nm") or item.get("stockName")
                if stock_name == target_name and code and re.fullmatch(r"[0-9A-Z]{6}", str(code)):
                    return str(code)

            for item in items:
                code = item.get("cd") or item.get("itemCode")
                if code and re.fullmatch(r"[0-9A-Z]{6}", str(code)):
                    return str(code)
    except Exception:
        pass

    try:
        search_url = f"https://search.naver.com/search.naver?query={quote(target_name + ' 주식')}"
        res = requests.get(search_url, headers=headers, timeout=5)
        res.raise_for_status()
        soup = BeautifulSoup(res.text, "html.parser")

        for a in soup.select("a[href]"):
            href = a.get("href", "")
            if "finance.naver.com" in href or "m.stock.naver.com" in href:
                m = re.search(r"(?:code=|/item/main/|/domestic/stock/)([0-9A-Z]{6})", href)
                if m:
                    return m.group(1)

        text = soup.get_text(" ", strip=True)
        m = re.search(rf"{re.escape(target_name)}\s*\(?([0-9A-Z]{{6}})\)?", text)
        if m:
            return m.group(1)
    except Exception:
        pass

    return None


def resolve_symbol(raw_input: str):
    """사용자 입력(종목명, 6자리 코드, 영문 티커)을 (종목명, 코드)로 변환"""
    if not raw_input or not raw_input.strip():
        return None, None

    val = raw_input.strip()

    if re.fullmatch(r"[A-Za-z]+", val):
        return val.upper(), val.upper()

    if re.fullmatch(r"[0-9A-Za-z]{6}", val):
        code_upper = val.upper()
        name = _naver_code_to_name(code_upper)
        return (name if name else code_upper), code_upper

    code = _naver_name_to_code(val)
    return val, code


@st.cache_data(ttl=300)
def fetch_price_data(code: str, lookback_days: int = 550):
    """가격 및 이동평균/기울기 지표 공통 로더 -> (DataFrame | None, error_msg | None)"""
    if not code:
        return None, "종목코드가 비어 있습니다."
    try:
        start_str = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        dd = fdr.DataReader(code, start_str)
        if dd is None or dd.empty:
            return None, f"DataReader 반환 데이터가 비어 있습니다 ({code}, {start_str}~)."

        dd = dd.reset_index()
        date_col = "Date" if "Date" in dd.columns else dd.columns[0]
        dd = dd.rename(columns={date_col: "Date"})
        dd["Date"] = pd.to_datetime(dd["Date"])

        if "Change" in dd.columns:
            dd["Change"] = round(pd.to_numeric(dd["Change"], errors="coerce") * 100, 2)
        else:
            dd["Change"] = round(dd["Close"].pct_change() * 100, 2)

        for n in [5, 10, 20, 60, 120]:
            dd[f"MA{n}"] = dd["Close"].rolling(window=n).mean()

        dd["MA5_d"] = dd["MA5"].diff()
        dd["MA10_d"] = dd["MA10"].diff()
        dd["S5"] = np.degrees(np.arctan(np.gradient(dd["MA5"].ffill().bfill().values)))
        dd["S10"] = np.degrees(np.arctan(np.gradient(dd["MA10"].ffill().bfill().values)))

        return dd.ffill().bfill(), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def find_extrema(values: pd.Series):
    """극대(peaks) 및 극소(valleys) 인덱스 반환"""
    v = values.dropna().values
    peaks, _ = find_peaks(v)
    valleys, _ = find_peaks(-v)
    return peaks, valleys


def find_cross_points(df: pd.DataFrame, col1: str, col2: str):
    """두 시계열 교차 인덱스 반환"""
    cross_points = []
    s1 = df[col1].values
    s2 = df[col2].values
    for i in range(1, len(df)):
        if (s1[i - 1] < s2[i - 1] and s1[i] > s2[i]) or (
            s1[i - 1] > s2[i - 1] and s1[i] < s2[i]
        ):
            cross_points.append(i)
    return cross_points


def build_fig_1y(item: str, full_df: pd.DataFrame, T: int = 365, N: int = 1):
    """1년 차트 (fig): Close, High, Low + 최저/최고점 일자 및 변동폭(%)만 표시"""
    end_idx = -(N - 1) if N > 1 else None
    start_idx = -(T + N - 1)
    d = full_df.iloc[start_idx:end_idx].copy()
    if d.empty:
        return None

    d["Date_str"] = d["Date"].dt.strftime("%y.%m.%d")
    dates_str = d["Date_str"].values
    x_axis = np.arange(len(d))
    d_len = len(d)

    min_pos = int(d["Close"].values.argmin())
    max_pos = int(d["Close"].values.argmax())
    p_min = float(d["Close"].iloc[min_pos])
    p_max = float(d["Close"].iloc[max_pos])
    gap_pct = ((p_max - p_min) / p_min * 100) if p_min != 0 else 0.0

    min_date_label = d["Date"].iloc[min_pos].strftime("%Y-%m-%d")
    max_date_label = d["Date"].iloc[max_pos].strftime("%Y-%m-%d")

    fig, ax1 = plt.subplots(figsize=(18, 6))

    ax1.plot(x_axis, d["Close"], color="black", linewidth=1.6, label="Close", zorder=10)
    ax1.plot(x_axis, d["High"], "--", color="red", linewidth=1.0, label="High", zorder=8)
    ax1.plot(x_axis, d["Low"], "--", color="blue", linewidth=1.0, label="Low", zorder=8)

    ax1.hlines(
        y=[p_max, p_min],
        xmin=0,
        xmax=d_len - 1,
        colors="crimson",
        linestyles=":",
        linewidth=1.4,
    )

    mid_x = d_len // 2
    ax1.annotate(
        "",
        xy=(mid_x, p_max),
        xytext=(mid_x, p_min),
        arrowprops=dict(arrowstyle="<->", color="crimson", linewidth=1.3),
    )
    ax1.text(
        mid_x,
        (p_max + p_min) / 2,
        f"{gap_pct:.1f}%",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        bbox=dict(boxstyle="round", fc="white", ec="crimson", alpha=0.85),
    )

    ax1.scatter([max_pos], [p_max], color="red", s=60, zorder=12)
    ax1.annotate(
        f"최고 {max_date_label}",
        xy=(max_pos, p_max),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
        color="red",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="red", alpha=0.85),
    )

    ax1.scatter([min_pos], [p_min], color="blue", s=60, zorder=12)
    ax1.annotate(
        f"최저 {min_date_label}",
        xy=(min_pos, p_min),
        xytext=(0, -10),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=10,
        fontweight="bold",
        color="blue",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="blue", alpha=0.85),
    )

    y_span = p_max - p_min if p_max != p_min else max(p_max * 0.1, 1.0)
    ax1.set_ylim(p_min - y_span * 0.18, p_max + y_span * 0.18)

    def format_date(x, pos=None):
        idx = int(round(x))
        if 0 <= idx < d_len:
            return dates_str[idx]
        return ""

    ax1.xaxis.set_major_formatter(ticker.FuncFormatter(format_date))
    ax1.xaxis.set_major_locator(ticker.MaxNLocator(integer=True, nbins=18))
    ax1.tick_params(axis="x", rotation=45, labelsize=9)
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"{int(x):,}"))
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.set_title( f"{item} (1년) ", fontsize=14, color="blue", pad=6, fontproperties=KR_FONT_PROP,)
    # ax1.set_title(f"{item} (1년 / T={T})", fontsize=14, color="blue", pad=8)
    fig.subplots_adjust(top=0.92, bottom=0.14, left=0.06, right=0.96)
    return fig


def build_fig_v(item: str, d: pd.DataFrame, T: int = 130, N: int = 1):
    """3단 종합 차트 (fig1)"""
    d = d.copy()
    d["Date_str"] = d["Date"].dt.strftime("%m.%d")
    dates_str = d["Date_str"].values
    x_axis = np.arange(len(d))
    d_len = len(d)

    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(3, 1, height_ratios=[0.4, 0.3, 0.3], hspace=0.02)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)

    ax1.plot(x_axis, d["Close"], color="black", linewidth=1.5, label="Close", zorder=10)
    ax1.plot(x_axis, d["High"], "--", color="red", linewidth=1)
    ax1.plot(x_axis, d["Low"], "--", color="blue", linewidth=1)

    ax1_t = ax1.twinx()
    ax1_t.bar(x_axis, d["Change"], alpha=0.25, color="gray", zorder=1)

    for i in [-3, -2, -1]:
        if abs(i) <= d_len:
            val = d["Change"].iloc[i]
            ax1_t.text(
                x_axis[i],
                val + (0.1 if val >= 0 else -0.5),
                str(val),
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=10,
                color="black",
                fontweight="bold",
            )

    for conf in [
        {"days": 20, "color": "black"},
        {"days": 40, "color": "blue"},
        {"days": 60, "color": "green"},
        {"days": 130, "color": "red"},
    ]:
        if d_len >= conf["days"]:
            idx_start = d_len - conf["days"]
            idx_end = d_len - 1
            d_sub = d.iloc[idx_start : idx_end + 1]
            p_max = d_sub["Close"].max()
            p_min = d_sub["Close"].min()
            gap_pct = (p_max - p_min) / p_min * 100 if p_min != 0 else 0.0

            ax1.hlines(
                y=[p_max, p_min],
                xmin=idx_start,
                xmax=idx_end,
                colors=conf["color"],
                linestyles=":",
                linewidth=1.5,
            )
            ax1.annotate(
                "",
                xy=(idx_start, p_max),
                xytext=(idx_start, p_min),
                arrowprops=dict(arrowstyle="<->", edgecolor=conf["color"]),
            )
            ax1.text(
                idx_start,
                (p_max + p_min) / 2,
                f"{gap_pct:.0f}%",
                ha="center",
                va="center",
                fontsize=12,
                bbox=dict(boxstyle="round", fc="white", ec=conf["color"], alpha=0.7),
            )

    ax1.set_title( f"{item} (T={T} ", fontsize=14, color="blue", pad=4, fontproperties=KR_FONT_PROP,)
    ax1.margins(y=0.02)

    ax2.plot(x_axis, d["Close"], "--", color="pink", linewidth=3, alpha=0.9)
    for n, c in zip([5, 20, 60, 120], ["green", "magenta", "blue", "black"]):
        ax2.plot(x_axis, d[f"MA{n}"], linestyle="-", label=f"MA{n}", color=c, linewidth=2)

    p_idx, v_idx = find_extrema(d["MA5"])
    ax2.scatter(p_idx, d["MA5"].iloc[p_idx], color="red", s=100, marker="o")
    ax2.scatter(v_idx, d["MA5"].iloc[v_idx], color="purple", s=100, marker="o")

    for i in find_cross_points(d, "Close", "MA20"):
        ax2.plot(i, d["Close"].iloc[i], "d", color="magenta", markersize=10, alpha=0.6)

    ax3.plot(x_axis, d["MA5"], label="MA5", color="red", linewidth=2.5)
    ax3.plot(x_axis, d["MA10"], label="MA10", color="blue", linewidth=2)

    ax3_t = ax3.twinx()
    ax3_t.bar(
        x_axis,
        d["MA5_d"],
        color=np.where(d["MA5_d"] >= 0, "royalblue", "salmon"),
        alpha=0.5,
    )

    def format_date(x, pos=None):
        idx = int(round(x))
        if 0 <= idx < d_len:
            return dates_str[idx]
        return ""

    ax3.xaxis.set_major_formatter(ticker.FuncFormatter(format_date))
    ax3.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    right_limit = d_len - N
    left_limit = max(0, right_limit - T)
    for ax in [ax1, ax2, ax3]:
        ax.set_xlim(left_limit, right_limit)

    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)
    fig.subplots_adjust(top=0.96, bottom=0.08, left=0.06, right=0.96)

    ax1.tick_params(axis="y", labelsize=6)
    ax3.tick_params(axis="x", rotation=45, labelsize=9)
    return fig


def build_fig_w(item: str, full_df: pd.DataFrame, T: int = 60, N: int = 1):
    """구간 상세 4단 차트 (fig2: T=90, fig3: T=30)"""
    end_idx = -(N - 1) if N > 1 else None
    start_idx = -(T + N - 1)
    d = full_df.iloc[start_idx:end_idx].copy()
    if d.empty:
        return None

    d["Date_str"] = d["Date"].dt.strftime("%m.%d")
    dates = d["Date_str"].values
    d_len = len(d)

    max_100 = d["Close"].max()
    min_100 = d["Close"].min()
    min_100_idx = int(d["Close"].values.argmin())
    min_100_date = dates[min_100_idx]

    d5 = d.tail(min(5, d_len))
    CC = d5["Close"].iloc[-1]
    max_5, min_5 = d5["Close"].max(), d5["Close"].min()
    gap_up_5 = (max_5 - CC) / CC * 100 if CC != 0 else 0.0
    gap_dn_5 = (CC - min_5) / CC * 100 if CC != 0 else 0.0

    peaks_day, valleys_day = find_extrema(d["Close"])
    peaks_5day, valleys_5day = find_extrema(d["MA5"])

    cross_20 = find_cross_points(d, "Close", "MA20")
    cross_60 = find_cross_points(d, "Close", "MA60")
    cross_120 = find_cross_points(d, "Close", "MA120")

    fig = plt.figure(figsize=(18.5, 11))
    gs = gridspec.GridSpec(4, 1, height_ratios=[0.3, 0.21, 0.21, 0.21], hspace=0.02)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax4 = fig.add_subplot(gs[3], sharex=ax1)

    ax1.set_title( f"{item} (T={T} ", fontsize=14, color="blue", pad=4, fontproperties=KR_FONT_PROP,)
    ax1.plot(dates, d["Close"], linewidth=1.4, label="Close")
    ax1.plot(dates, d["High"], "--", linewidth=1.0)
    ax1.plot(dates, d["Low"], "--", linewidth=1.0)
    ax1.axhline(max_100, linestyle=":", color="black", linewidth=1.0)
    ax1.axhline(min_100, linestyle=":", color="black", linewidth=1.0)
    ax1.plot(min_100_date, min_100, marker="d", color="magenta", markersize=16, zorder=6)

    periods_config = [
        {"days": 20, "text_idx": T - 19, "color": "black"},
        {"days": 40, "text_idx": T - 39, "color": "blue"},
        {"days": 60, "text_idx": T - 59, "color": "green"},
        {"days": 80, "text_idx": T - 79, "color": "black"},
        {"days": 100, "text_idx": 1, "color": "black"},
    ]
    if d_len > 20:
        for config in periods_config:
            if d_len >= config["days"]:
                d_sub = d.tail(config["days"])
                p_max = d_sub["Close"].max()
                p_min = d_sub["Close"].min()
                gap_pct = (p_max - p_min) / p_min * 100 if p_min != 0 else 0.0

                ax1.hlines(
                    y=[p_max, p_min],
                    xmin=d_sub["Date_str"].iloc[0],
                    xmax=d_sub["Date_str"].iloc[-1],
                    colors=config["color"],
                    linestyles=":",
                    linewidth=1.0,
                )
                pos_idx = max(0, min(config["text_idx"], d_len - 1))
                x_pos = dates[pos_idx]
                ax1.annotate(
                    "",
                    xy=(x_pos, p_max),
                    xytext=(x_pos, p_min),
                    arrowprops=dict(arrowstyle="<->", linewidth=1.2, edgecolor=config["color"]),
                )
                ax1.text(
                    x_pos,
                    (p_max + p_min) / 2,
                    f"{gap_pct:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=10,
                    bbox=dict(boxstyle="round", fc="white", ec=config["color"]),
                )

        periods = {"1M": 20, "2M": 40, "3M": 60, "4M": 80}
        colors = ["#FF5733", "#33FF57", "#3357FF", "#EDF51A"]
        for i, (_, offset) in enumerate(periods.items()):
            idx = d_len - 1 - offset
            if idx >= 0:
                ax1.plot(
                    dates[idx],
                    d["Close"].iloc[idx],
                    "o",
                    markersize=12,
                    markeredgecolor="black",
                    markerfacecolor=colors[i],
                    zorder=5,
                )

    ax1.text(dates[0], max_100, f" Max {int(max_100):,}", fontsize=12, va="bottom")
    ax1.text(dates[0], min_100, f" Min {int(min_100):,}", fontsize=12, va="top")

    ax1.hlines(
        y=[max_5, min_5],
        xmin=d5["Date_str"].iloc[0],
        xmax=d5["Date_str"].iloc[-1],
        colors="red",
        linestyles="--",
        linewidth=1.2,
    )
    x5_idx = max(0, min(T - 7, d_len - 1))
    x5_text_pos = dates[x5_idx]
    ax1.annotate(
        "",
        xy=(x5_text_pos, max_5),
        xytext=(x5_text_pos, CC),
        arrowprops=dict(arrowstyle="<->", color="red"),
    )
    ax1.text(
        x5_text_pos,
        (max_5 + CC) / 2,
        f"+{gap_up_5:.1f}%",
        ha="left",
        fontsize=11,
        bbox=dict(boxstyle="round", fc="mistyrose", alpha=0.8),
    )
    ax1.annotate(
        "",
        xy=(x5_text_pos, CC),
        xytext=(x5_text_pos, min_5),
        arrowprops=dict(arrowstyle="<->", color="blue"),
    )
    ax1.text(
        x5_text_pos,
        (CC + min_5) / 2,
        f"-{gap_dn_5:.1f}%",
        ha="right",
        fontsize=11,
        bbox=dict(boxstyle="round", fc="lightcyan", alpha=0.8),
    )

    ax1_t = ax1.twinx()
    ax1_t.bar(dates, d["Change"], alpha=0.25)
    for i in [-3, -2, -1]:
        if abs(i) <= d_len:
            ax1_t.text(
                dates[i],
                d["Change"].iloc[i] + 0.1,
                str(d["Change"].iloc[i]),
                ha="center",
                va="bottom",
                fontsize=11,
                color="black",
            )
    ax1_t.tick_params(axis="y", labelsize=6)
    ax1.tick_params(axis="y", labelsize=6)

    ax2.plot(dates, d["Close"], linestyle="--", color="pink")
    ax2.plot(dates, d["MA5"], linestyle="-.", color="green", label="MA5")
    ax2.plot(dates, d["MA10"], linestyle="-.", color="black", label="MA10")
    ax2.plot(dates, d["MA20"], linestyle="-", color="magenta", label="MA20")
    ax2.plot(dates, d["MA60"], linestyle="-", color="blue", label="MA60")
    ax2.plot(dates, d["MA120"], linestyle="-", color="black", label="MA120")
    ax2.axhline(round(d["Close"].mean(), 1), color="orange", linestyle="--")

    ax2.plot(dates[valleys_day], d["Close"].iloc[valleys_day], "o", color="purple", markersize=5)
    ax2.plot(dates[peaks_day], d["Close"].iloc[peaks_day], "o", color="orange", markersize=5)
    ax2.plot(dates[peaks_5day], d["MA5"].iloc[peaks_5day], "o", color="red", markersize=11)
    ax2.plot(dates[valleys_5day], d["MA5"].iloc[valleys_5day], "o", color="purple", markersize=12)

    for idx_c, col_c, sz_c in [
        (cross_20, "magenta", 16),
        (cross_60, "blue", 12),
        (cross_120, "black", 11),
    ]:
        if idx_c:
            last_i = idx_c[-1]
            val_c = d[["Close", "MA20"]].iloc[last_i].mean()
            ax2.plot(dates[last_i], val_c, "d", color=col_c, markersize=sz_c)

    ax2.tick_params(axis="y", labelsize=6)

    ax3.plot(dates, d["MA5"], label="MA5", color="red", linewidth=1.5)
    ax3.plot(dates, d["MA10"], label="MA10", color="blue", linewidth=1.3)
    ax32 = ax3.twinx()
    ax32.bar(
        dates,
        d["MA5_d"],
        color=np.where(d["MA5_d"] >= 0, "royalblue", "salmon"),
        alpha=0.5,
    )
    ax32.axhline(y=0, color="green", linestyle="--", linewidth=2)
    ax3.tick_params(axis="y", labelsize=6)
    ax32.tick_params(axis="y", labelsize=6)

    d["S5_detail"] = d["S5"].clip(lower=89.7)
    d["S10_detail"] = d["S10"].clip(lower=89.7)
    ax4.plot(dates, d["MA5_d"], label="MA5변화", color="green", linestyle="-", alpha=0.5)
    ax4.legend(loc="upper left", fontsize=11, frameon=False)
    ax4.axhline(y=0, color="orange", linestyle="--", linewidth=1)
    ax4.tick_params(axis="x", rotation=45, labelsize=10)

    ax5 = ax4.twinx()
    ax5.plot(dates, d["S5_detail"], label="S5", color="magenta", linestyle="-.", linewidth=2)
    ax5.plot(dates, d["S10_detail"], label="S10", linestyle="--", color="blue", linewidth=1)
    ax5.set_ylim(89.68, 90.03)
    ax5.set_yticks(np.arange(89.68, 90.03, 0.05))
    ax5.tick_params(axis="y", labelsize=6)

    ax6 = ax4.twinx()
    ax6.plot(dates, d["Close"], label="종가", linestyle="-", color="black", linewidth=2, alpha=0.6)
    ax6.tick_params(axis="y", labelsize=6)

    for ax in [ax1, ax2, ax3, ax4]:
        for j in range(d_len):
            ax.axvline(x=dates[j], color="lightgray", linestyle=":", linewidth=1)

    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)
    plt.setp(ax3.get_xticklabels(), visible=False)
    fig.subplots_adjust(hspace=0.05, left=0.05, right=0.95, top=0.95, bottom=0.08)
    return fig


@st.cache_data(ttl=600)
def fetch_multi_year_data(code: str, start_date: str = "2022-01-01"):
    """연도별 비교 차트용 데이터 조회 -> (DataFrame | None, error_msg | None)"""
    if not code:
        return None, "종목코드가 비어 있습니다."
    try:
        df = fdr.DataReader(code, start_date)
        if df is None or df.empty:
            return None, f"연도별 데이터가 비어 있습니다 ({code}, {start_date}~)."
        df = df.copy()
        df.index = pd.to_datetime(df.index)
        return df.sort_index(), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"

def build_fig_year(item: str, code: str):
    """연도별 2개월 구간 비교 차트 (fig4)"""
    df, err = fetch_multi_year_data(code, "2022-01-01")
    if df is None:
        return None, err

    years = [2022, 2023, 2024, 2025, 2026]
    start_md = (1, 1)
    end_md = (12, 30)
    bimonthly_periods = [
        (1, 2, "1"),
        (3, 4, "3"),
        (5, 6, "5월"),
        (7, 8, "7월"),
        (9, 10, "9월"),
        (11, 12, "11월"),
    ]

    fig, axes = plt.subplots(nrows=len(years), ncols=1, figsize=(15, 3.2 * len(years)), sharex=True)
    if len(years) == 1:
        axes = [axes]

    for ax, yr in zip(axes, years):
        sub_df = df.loc[f"{yr}-{start_md[0]:02d}-{start_md[1]:02d}" : f"{yr}-{end_md[0]:02d}-{end_md[1]:02d}"].copy()
        if sub_df.empty:
            continue

        sub_df["DummyDate"] = sub_df.index.map(lambda dt: dt.replace(year=2000))
        ax.plot(sub_df["DummyDate"], sub_df["Close"], color="#1f77b4", linewidth=1.6, zorder=2)

        period_pct_texts = []
        for m_start, m_end, p_label in bimonthly_periods:
            p_df = sub_df[(sub_df.index.month >= m_start) & (sub_df.index.month <= m_end)]
            if p_df.empty:
                period_pct_texts.append(f"{p_label}: -")
                continue

            min_idx = p_df["Close"].idxmin()
            max_idx = p_df["Close"].idxmax()
            min_price = p_df.loc[min_idx, "Close"]
            max_price = p_df.loc[max_idx, "Close"]
            min_dummy_date = p_df.loc[min_idx, "DummyDate"]
            max_dummy_date = p_df.loc[max_idx, "DummyDate"]

            pct_change = ((max_price - min_price) / min_price) * 100 if min_price != 0 else 0.0
            period_pct_texts.append(f"{p_label} +{pct_change:.1f}%")

            ax.scatter([min_dummy_date], [min_price], color="#0051c7", s=28, zorder=4)
            ax.scatter([max_dummy_date], [max_price], color="#d62728", s=28, zorder=4)

            ax.annotate(
                f"최저 {min_idx.strftime('%m-%d')}",
                xy=(min_dummy_date, min_price),
                xytext=(0, -8),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=7.2,
                fontweight="bold",
                color="#0051c7",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.7),
            )
            ax.annotate(
                f"최고 {max_idx.strftime('%m-%d')}",
                xy=(max_dummy_date, max_price),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color="#d62728",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.7),
            )

        y_min = sub_df["Close"].min()
        y_max = sub_df["Close"].max()
        y_span = y_max - y_min if y_max != y_min else y_max * 0.1
        ax.set_ylim(y_min - y_span * 0.25, y_max + y_span * 0.28)

        pct_summary = "  |  ".join(period_pct_texts)
        ax.text(
            0.012,
            0.92,
            f"{yr}년   [{pct_summary}]",
            transform=ax.transAxes,
            fontsize=8.2,
            fontweight="bold",
            color="#222222",
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#cccccc", alpha=0.92),
            zorder=5,
        )
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, loc: f"{int(x):,}"))

    bottom_ax = axes[-1]
    bottom_ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    bottom_ax.xaxis.set_major_formatter(mdates.DateFormatter("%m월"))
    plt.setp(bottom_ax.get_xticklabels(), rotation=0, ha="center", fontsize=9)
    bottom_ax.set_xlim(
        pd.Timestamp(f"2000-{start_md[0]:02d}-{start_md[1]:02d}"),
        pd.Timestamp(f"2000-{end_md[0]:02d}-{end_md[1]:02d}"),
    )
    fig.suptitle(f"{item}", fontsize=12, fontweight="bold", y=0.985, fontproperties=KR_FONT_PROP,)
    plt.tight_layout()
    return fig, None


def render_chart(fig):
    if fig is not None:
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


def render_quick_links(item: str, code: str):
    btn = "padding:3px 9px;border:1px solid #bbb;border-radius:4px;text-decoration:none;font-size:15px;margin:2px 20px 2px 0;"

    url_think = f"https://www.thinkpool.com/item/{code}"
    url_nv = f"https://stock.naver.com/domestic/stock/{code}/price"
    url_tr = f"https://kr.tradingview.com/chart/Y3Tq45pg/?symbol=KRX%3A{code}"
    url_Np = f"https://m.stock.naver.com/domestic/stock/{code}/total?domesticStockExchange=KRX"
    url_min = f"https://search.naver.com/search.naver?where=news&query={quote(str(item))}"
    url_ggl = f"https://news.google.com/search?q={quote(str(item))}&hl=ko&gl=KR&ceid=KR:ko"

    st.markdown(
        f'<a href="{url_think}" target="_blank" style="{btn}">Think</a>'
        f'<a href="{url_nv}"    target="_blank" style="{btn}">Nv</a>'
        f'<a href="{url_tr}"    target="_blank" style="{btn}">Tr</a>'
        f'<a href="{url_Np}"    target="_blank" style="{btn}">Np</a>'
        f'<a href="{url_min}"   target="_blank" style="{btn}">Q</a>'
        f'<a href="{url_ggl}"   target="_blank" style="{btn}">Goog</a>',
        unsafe_allow_html=True,
    )


def render_external_charts(code: str):
    cols1 = st.columns(3)
    chart_specs = [
        (cols1[0], f"https://webchart.thinkpool.com/2021ReNew/CumulationSelling/A{code}.png", "투자자"),
        (cols1[1], f"https://ssl.pstatic.net/imgfinance/chart/item/area/week/{code}.png", "5일 주가"),
        (cols1[2], f"https://webchart.thinkpool.com/2021ReNew/stock1day_volume/A{code}.png", "매물대"),
    ]
    for col, img_url, cap in chart_specs:
        with col:
            try:
                col.image(img_url, use_container_width=True, caption=cap)
            except Exception:
                col.caption(f"{cap} 이미지 로드 실패")


st.title("주식 차트 대시보드")

if "active_query" not in st.session_state:
    st.session_state["active_query"] = "000660"

with st.form("stock_input_form"):
    col_in, col_btn = st.columns([4, 1])
    with col_in:
        user_query = st.text_input(
            "종목명, 6자리 종목코드, 또는 미국 티커 입력",
            value=st.session_state["active_query"],
            placeholder="예: 000660, 삼성전자, NVDA",
        )
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("조회", use_container_width=True)

if submitted and user_query:
    st.session_state["active_query"] = user_query.strip()

query_to_run = st.session_state["active_query"]
if query_to_run:
    it, co = resolve_symbol(query_to_run)
    if not co:
        st.error(f"'{query_to_run}'에 해당하는 종목코드를 찾지 못했습니다.")
    else:
        st.caption(f"종목: **{it}** (`{co}`)")
        render_quick_links(it, co)
        render_external_charts(co)

        base_df, err_msg = fetch_price_data(co, lookback_days=550)
        if base_df is None or base_df.empty:
            st.error(f"'{it} ({co})' 시세 데이터를 불러오지 못했습니다. ({err_msg})")
        else:
            fig = build_fig_1y(it, base_df, T=365, N=1)
            fig1 = build_fig_v(it, base_df, T=160, N=1)
            fig2 = build_fig_w(it, base_df, T=90, N=1)
            fig3 = build_fig_w(it, base_df, T=30, N=1)
            fig4, err4 = build_fig_year(it, co)

            st.subheader("1. 1년")
            render_chart(fig)

            st.subheader("2. 반기")
            render_chart(fig1)

            st.subheader("3. 분기")
            render_chart(fig2)

            st.subheader("4. 1달")
            render_chart(fig3)

            st.subheader("5. 연도별")
            if fig4 is None and err4:
                st.warning(f"연도별 차트를 생성하지 못했습니다: {err4}")
            else:
                render_chart(fig4)
