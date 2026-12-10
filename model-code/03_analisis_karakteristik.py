"""
03_analisis_karakteristik.py
Subbab 4.3: Hasil Analisis Karakteristik Penjualan

Membaca data kalender hasil pra-pemrosesan (output/data/data_kalender.csv)
dan melakukan analisis karakteristik penjualan:
- Subbab 4.3.1: Rata-rata bergerak 7 hari -> Tabel 4.4 & Gambar 4.4
- Subbab 4.3.2: Distribusi penjualan (skewness 0,09), selisih mutlak antarhari
  operasional berurutan (12,15 cup) -> Gambar 4.5
- Subbab 4.3.3: Statistik per hari dalam seminggu + rasio pekan 13 pekan penuh,
  uji Kruskal-Wallis dan Friedman -> Tabel 4.5 & Gambar 4.6
- Subbab 4.3.4: Autokorelasi lag 1 s.d. 14 pada kalender lengkap -> Gambar 4.7
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from utils_proyek import (
    BULAN_PANJANG,
    BULAN_SINGKAT,
    DATA_DIR,
    DPI_EKSPOR,
    GRAFIK_DIR,
    HARI_ID,
    WARNA_BIRU,
    WARNA_GRID,
    WARNA_MERAH,
    ensure_output_dirs,
    format_angka_id,
    save_table_outputs,
    setup_plot_style,
)


def fmt_rentang_id(t_awal: pd.Timestamp, t_akhir: pd.Timestamp) -> str:
    """Memformat rentang tanggal laporan, mis. '11–17 Agustus 2026'."""
    if t_awal.month == t_akhir.month and t_awal.year == t_akhir.year:
        return f"{t_awal.day}–{t_akhir.day} {BULAN_PANJANG[t_akhir.month - 1]} {t_akhir.year}"
    return (
        f"{t_awal.day} {BULAN_PANJANG[t_awal.month - 1]}–"
        f"{t_akhir.day} {BULAN_PANJANG[t_akhir.month - 1]} {t_akhir.year}"
    )


def hitung_moving_average_7(cal: pd.DataFrame) -> pd.Series:
    """
    Menghitung rata-rata bergerak 7 hari (jendela 7 tanggal kalender berakhir di t,
    dibagi banyaknya hari operasional dalam jendela tersebut).
    """
    ma_vals = []
    dates = cal.index
    for i in range(len(cal)):
        if i < 6:
            ma_vals.append(np.nan)
        else:
            win = cal.iloc[i - 6 : i + 1]
            ops_win = win.loc[win["is_operating"], "sales_actual"]
            ma_vals.append(float(ops_win.sum() / len(ops_win)))
    return pd.Series(ma_vals, index=dates, name="ma_7")


def buat_tabel_4_4(cal: pd.DataFrame) -> pd.DataFrame:
    """Menyusun Tabel 4.4 Rata-rata bergerak 7 hari pada jendela yang dibahas."""
    jendela_list = [
        (pd.Timestamp("2026-08-11"), pd.Timestamp("2026-08-17")),
        (pd.Timestamp("2026-10-17"), pd.Timestamp("2026-10-23")),
        (pd.Timestamp("2026-10-24"), pd.Timestamp("2026-10-30")),
        (pd.Timestamp("2026-11-04"), pd.Timestamp("2026-11-10")),
        (pd.Timestamp("2026-11-18"), pd.Timestamp("2026-11-24")),
    ]
    rows = []
    for t_awal, t_akhir in jendela_list:
        win = cal.loc[t_awal:t_akhir]
        ops_win = win.loc[win["is_operating"], "sales_actual"]
        total_cup = int(round(float(ops_win.sum())))
        n_ops = int(len(ops_win))
        ma = float(ops_win.sum() / n_ops)
        rows.append({
            "Jendela": fmt_rentang_id(t_awal, t_akhir),
            "Hari operasional": format_angka_id(n_ops, decimals=0),
            "Total penjualan (cup)": format_angka_id(total_cup, decimals=0),
            "Rata-rata bergerak (cup)": format_angka_id(ma, decimals=2),
        })
    return pd.DataFrame(rows)


def buat_gambar_4_4(cal: pd.DataFrame, ma_7: pd.Series) -> None:
    """Membuat Gambar 4.4 Penjualan harian dan rata-rata bergerak 7 hari."""
    fig, ax = plt.subplots(figsize=(8.2, 4.2))

    ax.plot(
        cal.index,
        cal["sales_actual"],
        "o-",
        color="#9CB3C9",
        lw=1.0,
        ms=2.8,
        label="Penjualan harian",
        zorder=2,
    )
    ax.plot(
        ma_7.index,
        ma_7.values,
        "-",
        color=WARNA_MERAH,
        lw=1.8,
        label="Rata-rata bergerak 7 hari",
        zorder=3,
    )

    ticks = pd.date_range(cal.index.min(), cal.index.max(), freq="14D")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{d.day} {BULAN_SINGKAT[d.month - 1]}" for d in ticks])
    ax.set_xlim(cal.index.min() - pd.Timedelta(days=2.5), cal.index.max() + pd.Timedelta(days=2.5))
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Tanggal (2026)")
    ax.set_ylabel("Jumlah cup")

    ax.grid(axis="y", color=WARNA_GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, frameon=False)

    plt.tight_layout()
    fig.savefig(GRAFIK_DIR / "Gambar_4_4_rata_rata_bergerak_7hari.png", dpi=DPI_EKSPOR, bbox_inches="tight")
    plt.close(fig)


def buat_gambar_4_5(ops: pd.Series) -> tuple[float, float]:
    """Membuat Gambar 4.5 Distribusi jumlah penjualan harian (histogram 10 cup)."""
    bins = np.arange(0, 101, 10)
    counts, edges = np.histogram(ops.values, bins=bins)
    rata2 = float(ops.mean())
    rata2_txt = format_angka_id(rata2, decimals=2)

    fig, ax = plt.subplots(figsize=(7.6, 4.1))
    widths = np.diff(edges)
    bars = ax.bar(
        edges[:-1],
        counts,
        width=widths,
        align="edge",
        color=WARNA_BIRU,
        edgecolor="white",
        linewidth=1.0,
        zorder=2,
    )

    for bar, cnt in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + 0.45,
            str(int(cnt)),
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#222222",
        )

    ax.axvline(
        rata2,
        color=WARNA_MERAH,
        ls="--",
        lw=1.3,
        label=f"Rata-rata ({rata2_txt} cup)",
        zorder=3,
    )

    ax.set_xticks(bins)
    ax.set_xlim(-2, 102)
    ax.set_ylim(0, 31.5)
    ax.set_yticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("Jumlah penjualan (cup)")
    ax.set_ylabel("Banyak hari")

    ax.grid(axis="y", color=WARNA_GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=False)

    plt.tight_layout()
    fig.savefig(GRAFIK_DIR / "Gambar_4_5_distribusi_penjualan.png", dpi=DPI_EKSPOR, bbox_inches="tight")
    plt.close(fig)

    skew_val = float(stats.skew(ops.to_numpy(dtype=float), bias=True))
    return rata2, skew_val


def hitung_selisih_mutlak_berurutan(cal: pd.DataFrame) -> tuple[int, int, float]:
    """Menghitung selisih mutlak antar dua hari operasional yang berurutan secara kalender."""
    diffs = []
    for i in range(1, len(cal)):
        if cal["is_operating"].iloc[i] and cal["is_operating"].iloc[i - 1]:
            diffs.append(abs(float(cal["sales_actual"].iloc[i]) - float(cal["sales_actual"].iloc[i - 1])))
    n_pairs = len(diffs)
    total_diff = int(round(sum(diffs)))
    mean_diff = float(np.mean(diffs))
    return n_pairs, total_diff, mean_diff


def buat_tabel_4_5_dan_uji(cal: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Menyusun Tabel 4.5 (statistik per hari + rasio pekan 13 pekan penuh) dan uji Kruskal-Wallis & Friedman."""
    ops = cal.loc[cal["is_operating"]].copy()

    # 13 pekan penuh: Senin 17 Agustus 2026 s.d. Minggu 15 November 2026
    pekan_awal = pd.Timestamp("2026-08-17")
    pekan_akhir = pd.Timestamp("2026-11-15")
    full_weeks = cal.loc[pekan_awal:pekan_akhir].copy()
    assert bool(full_weeks["is_operating"].all()), "13 pekan penuh harus seluruhnya hari operasional."
    assert len(full_weeks) == 13 * 7

    full_weeks["pekan_ke"] = np.arange(len(full_weeks)) // 7
    weekly_means = full_weeks.groupby("pekan_ke")["sales_actual"].transform("mean")
    full_weeks["rasio_pekan"] = full_weeks["sales_actual"] / weekly_means
    rasio_by_day = full_weeks.groupby("day_name")["rasio_pekan"].mean().reindex(HARI_ID)

    rows = []
    groups_kw = []
    for h in HARI_ID:
        vals = ops.loc[ops["day_name"] == h, "sales_actual"]
        groups_kw.append(vals.values)
        rows.append({
            "Hari": h,
            "n": format_angka_id(len(vals), decimals=0),
            "Rata-rata": format_angka_id(vals.mean(), decimals=2),
            "Median": format_angka_id(vals.median(), decimals=0),
            "SD": format_angka_id(vals.std(ddof=1), decimals=2),
            "Min.": format_angka_id(vals.min(), decimals=0),
            "Maks.": format_angka_id(vals.max(), decimals=0),
            "Rasio pekan": format_angka_id(rasio_by_day.loc[h], decimals=2),
        })
    tabel_4_5 = pd.DataFrame(rows)

    # Uji Kruskal-Wallis (7 kelompok hari)
    kw_stat, kw_p = stats.kruskal(*groups_kw)

    # Uji Friedman (13 blok pekan x 7 hari)
    piv = full_weeks.pivot(index="pekan_ke", columns="day_name", values="sales_actual")[HARI_ID]
    fr_stat, fr_p = stats.friedmanchisquare(*[piv[h].values for h in HARI_ID])

    uji_info = {
        "kw_H": float(kw_stat),
        "kw_p": float(kw_p),
        "fr_chi2": float(fr_stat),
        "fr_p": float(fr_p),
    }
    return tabel_4_5, uji_info


def buat_gambar_4_6(cal: pd.DataFrame) -> None:
    """Membuat Gambar 4.6 Sebaran penjualan berdasarkan hari dalam seminggu (boxplot + rata-rata)."""
    ops = cal.loc[cal["is_operating"]].copy()
    data_hari = [ops.loc[ops["day_name"] == h, "sales_actual"].values for h in HARI_ID]
    means = [float(np.mean(g)) for g in data_hari]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bp = ax.boxplot(
        data_hari,
        patch_artist=True,
        widths=0.5,
        boxprops=dict(facecolor="#D6E2EE", edgecolor="#222222", linewidth=1.0),
        medianprops=dict(color="#111111", linewidth=1.5),
        whiskerprops=dict(color="#222222", linewidth=1.0),
        capprops=dict(color="#222222", linewidth=1.0),
        flierprops=dict(marker="o", markersize=4.2, markerfacecolor="none", markeredgecolor="#333333", markeredgewidth=0.9),
    )
    _ = bp
    ax.set_xticks(np.arange(1, len(HARI_ID) + 1))
    ax.set_xticklabels(HARI_ID)

    ax.plot(
        np.arange(1, len(HARI_ID) + 1),
        means,
        "D",
        color=WARNA_MERAH,
        markersize=5.5,
        label="Rata-rata",
        zorder=4,
    )

    ax.set_ylim(0, 105)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Hari dalam seminggu")
    ax.set_ylabel("Jumlah penjualan (cup)")

    ax.grid(axis="y", color=WARNA_GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=False)

    plt.tight_layout()
    fig.savefig(GRAFIK_DIR / "Gambar_4_6_boxplot_per_hari.png", dpi=DPI_EKSPOR, bbox_inches="tight")
    plt.close(fig)


def hitung_autokorelasi(series: pd.Series, max_lag: int = 14) -> pd.Series:
    """
    Menghitung koefisien autokorelasi standar (dibagi total jumlah kuadrat selisih
    pada seluruh deret) pada kalender lengkap (106 tanggal dengan imputasi 19 Nov).
    """
    y = series.to_numpy(dtype=float)
    y_mean = float(np.mean(y))
    denom = float(np.sum((y - y_mean) ** 2))
    acf_vals = {}
    for k in range(1, max_lag + 1):
        num = float(np.sum((y[k:] - y_mean) * (y[:-k] - y_mean)))
        acf_vals[k] = num / denom
    return pd.Series(acf_vals, name="autokorelasi")


def buat_gambar_4_7(acf: pd.Series, n_obs: int) -> float:
    """Membuat Gambar 4.7 Koefisien autokorelasi penjualan harian lag 1 s.d. 14."""
    batas = 1.96 / np.sqrt(n_obs)
    fitur_lags = {1, 2, 3, 7}
    colors = [WARNA_MERAH if lag in fitur_lags else WARNA_BIRU for lag in acf.index]

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    ax.bar(acf.index, acf.values, color=colors, width=0.62, zorder=2)
    ax.axhline(0.0, color="#222222", lw=0.9, zorder=3)
    ax.axhline(batas, color="#888888", ls="--", lw=1.0, zorder=1)
    ax.axhline(-batas, color="#888888", ls="--", lw=1.0, zorder=1)
    ax.text(
        14.0,
        batas + 0.015,
        f"±{format_angka_id(batas, decimals=2)}",
        ha="center",
        va="bottom",
        color="#777777",
        fontsize=8.5,
    )

    ax.set_xticks(list(acf.index))
    ax.set_xlim(0.2, 14.8)
    ax.set_ylim(-0.30, 0.65)
    ax.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    ax.set_xlabel("Lag (hari)")
    ax.set_ylabel("Koefisien autokorelasi")

    ax.grid(axis="y", color=WARNA_GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(GRAFIK_DIR / "Gambar_4_7_autokorelasi_lag14.png", dpi=DPI_EKSPOR, bbox_inches="tight")
    plt.close(fig)
    return float(batas)


def main() -> None:
    ensure_output_dirs()
    setup_plot_style()

    cal = pd.read_csv(DATA_DIR / "data_kalender.csv", parse_dates=["tanggal"]).set_index("tanggal")
    cal["is_operating"] = cal["is_operating"].astype(bool)
    ops = cal.loc[cal["is_operating"], "sales_actual"]

    # Subbab 4.3.1
    ma_7 = hitung_moving_average_7(cal)
    tabel_4_4 = buat_tabel_4_4(cal)
    csv_4_4, xlsx_4_4 = save_table_outputs(
        tabel_4_4,
        stem="Tabel_4_4_rata_rata_bergerak_7hari",
        title="Tabel 4.4 Rata-rata bergerak 7 hari pada jendela yang dibahas",
        col_widths={
            "Jendela": 24,
            "Hari operasional": 18,
            "Total penjualan (cup)": 22,
            "Rata-rata bergerak (cup)": 24,
        },
    )
    buat_gambar_4_4(cal, ma_7)
    print("\n=== TABEL 4.4 ===")
    print(tabel_4_4.to_string(index=False))

    # Subbab 4.3.2
    rata2, skew_val = buat_gambar_4_5(ops)
    n_pairs, total_diff, mean_diff = hitung_selisih_mutlak_berurutan(cal)
    print("\n=== SUBBAB 4.3.2 DISTRIBUSI & FLUKTUASI ===")
    print(f"Rata-rata penjualan     : {rata2:.2f} cup")
    print(f"Koefisien kemencengan   : {skew_val:.4f} (laporan: 0,09)")
    print(f"Pasangan hari berurutan : {n_pairs} | Total selisih mutlak: {total_diff} | Rata-rata: {mean_diff:.4f} cup (laporan: 12,15)")

    # Subbab 4.3.3
    tabel_4_5, uji_info = buat_tabel_4_5_dan_uji(cal)
    csv_4_5, xlsx_4_5 = save_table_outputs(
        tabel_4_5,
        stem="Tabel_4_5_statistik_per_hari",
        title="Tabel 4.5 Statistik penjualan es jeruk peras berdasarkan hari dalam seminggu",
        col_widths={
            "Hari": 12, "n": 8, "Rata-rata": 12, "Median": 10,
            "SD": 10, "Min.": 10, "Maks.": 10, "Rasio pekan": 14,
        },
    )
    buat_gambar_4_6(cal)
    print("\n=== TABEL 4.5 ===")
    print(tabel_4_5.to_string(index=False))
    print("\n=== UJI STATISTIK ANTARHARI (SUBBAB 4.3.3) ===")
    print(f"Uji Kruskal-Wallis : H = {uji_info['kw_H']:.2f}, p = {uji_info['kw_p']:.2f} (laporan: H = 2,83; p = 0,83)")
    print(f"Uji Friedman       : chi2(6) = {uji_info['fr_chi2']:.2f}, p = {uji_info['fr_p']:.3f} (laporan: chi2(6) = 12,93; p = 0,044)")

    # Subbab 4.3.4
    acf = hitung_autokorelasi(cal["sales_feature"], max_lag=14)
    batas_acf = buat_gambar_4_7(acf, len(cal))
    print("\n=== AUTOKORELASI LAG 1-14 (SUBBAB 4.3.4) ===")
    print(f"Batas pendekatan (±1.96/sqrt({len(cal)})): ±{batas_acf:.4f} (laporan: ±0,19)")
    for lag, val in acf.items():
        print(f"  Lag {lag:2d}: {val:+.4f}")

    print(f"\nTersimpan: {csv_4_4}")
    print(f"Tersimpan: {xlsx_4_4}")
    print(f"Tersimpan: {csv_4_5}")
    print(f"Tersimpan: {xlsx_4_5}")
    print(f"Tersimpan: {GRAFIK_DIR / 'Gambar_4_4_rata_rata_bergerak_7hari.png'}")
    print(f"Tersimpan: {GRAFIK_DIR / 'Gambar_4_5_distribusi_penjualan.png'}")
    print(f"Tersimpan: {GRAFIK_DIR / 'Gambar_4_6_boxplot_per_hari.png'}")
    print(f"Tersimpan: {GRAFIK_DIR / 'Gambar_4_7_autokorelasi_lag14.png'}")


if __name__ == "__main__":
    main()
