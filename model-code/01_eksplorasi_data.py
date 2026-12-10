"""
01_eksplorasi_data.py
Subbab 4.1: Gambaran Umum Data Penjualan

Membaca dataset utama (dataset_penjualan_es_jeruk_peras.xlsx) hanya untuk kolom
tanggal dan jumlah cup pada periode 11 Agustus - 24 November 2026 (mengabaikan
kolom pengeluaran/pemasukan serta data di luar rentang tersebut), lalu menghasilkan:
- Tabel 4.1 Statistik deskriptif jumlah penjualan harian (.csv dan .xlsx)
- Gambar 4.1 Grafik penjualan harian es jeruk peras (.png 300 DPI)
- Gambar 4.2 Rata-rata penjualan berdasarkan hari dalam seminggu (.png 300 DPI)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils_proyek import (
    BULAN_PANJANG,
    BULAN_SINGKAT,
    DPI_EKSPOR,
    GRAFIK_DIR,
    HARI_ID,
    HARI_LIBUR_HISTORIS,
    TANGGAL_AKHIR,
    TANGGAL_AWAL,
    WARNA_ABU,
    WARNA_BIRU,
    WARNA_GRID,
    WARNA_MERAH,
    ensure_output_dirs,
    format_angka_id,
    load_main_dataset_raw,
    save_table_outputs,
    setup_plot_style,
)


def fmt_kuartil_id(val: float) -> str:
    """Memformat median/kuartil: tanpa desimal jika bulat, 1 desimal jika pecahan (.5)."""
    if abs(val - round(val)) < 1e-9:
        return format_angka_id(val, decimals=0)
    return format_angka_id(val, decimals=1)


def buat_tabel_4_1(cal: pd.DataFrame) -> pd.DataFrame:
    """Menyusun Tabel 4.1 Statistik deskriptif pada seluruh periode dan menurut bulan."""
    segmen = [
        ("Seluruh periode", cal),
        ("Agustus", cal[cal.index.month == 8]),
        ("September", cal[cal.index.month == 9]),
        ("Oktober", cal[cal.index.month == 10]),
        ("November", cal[cal.index.month == 11]),
    ]

    baris_nama = [
        "Banyak tanggal kalender",
        "Banyak hari operasional",
        "Total penjualan (cup)",
        "Rata-rata (cup)",
        "Median (cup)",
        "Standar deviasi (cup)",
        "Minimum (cup)",
        "Kuartil pertama (cup)",
        "Kuartil ketiga (cup)",
        "Maksimum (cup)",
    ]

    data_tabel: dict[str, list[str]] = {"Statistik": baris_nama}
    for label, sub in segmen:
        ops = sub.loc[sub["is_operating"], "sales_actual"]
        data_tabel[label] = [
            format_angka_id(len(sub), decimals=0),
            format_angka_id(int(sub["is_operating"].sum()), decimals=0),
            format_angka_id(ops.sum(), decimals=0),
            format_angka_id(ops.mean(), decimals=2),
            fmt_kuartil_id(ops.median()),
            format_angka_id(ops.std(ddof=1), decimals=2),
            format_angka_id(ops.min(), decimals=0),
            fmt_kuartil_id(ops.quantile(0.25)),
            fmt_kuartil_id(ops.quantile(0.75)),
            format_angka_id(ops.max(), decimals=0),
        ]

    return pd.DataFrame(data_tabel)


def buat_gambar_4_1(cal: pd.DataFrame, rata2: float) -> None:
    """Membuat Gambar 4.1 Grafik penjualan harian periode 11 Agustus - 24 November 2026."""
    rata2_txt = format_angka_id(rata2, decimals=2)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))

    ax.plot(
        cal.index,
        cal["sales_actual"],
        "o-",
        color=WARNA_BIRU,
        lw=1.3,
        ms=3.2,
        label="Penjualan harian",
        zorder=3,
    )
    ax.axhline(
        rata2,
        color=WARNA_MERAH,
        ls="--",
        lw=1.2,
        label=f"Rata-rata ({rata2_txt} cup)",
        zorder=2,
    )

    for tgl_libur in HARI_LIBUR_HISTORIS:
        ax.axvline(tgl_libur, color=WARNA_ABU, ls=":", lw=1.1, zorder=1)
        ax.text(
            tgl_libur - pd.Timedelta(days=1.2),
            88,
            f"{tgl_libur.day} {BULAN_SINGKAT[tgl_libur.month - 1]}\n(libur)",
            ha="right",
            va="top",
            color=WARNA_ABU,
            fontsize=8.5,
        )

    ticks = pd.date_range(cal.index.min(), cal.index.max(), freq="14D")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{d.day} {BULAN_SINGKAT[d.month - 1]}" for d in ticks])
    ax.set_xlim(cal.index.min() - pd.Timedelta(days=2.5), cal.index.max() + pd.Timedelta(days=2.5))
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Tanggal (2026)")
    ax.set_ylabel("Jumlah penjualan (cup)")

    ax.grid(axis="y", color=WARNA_GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, frameon=False)

    plt.tight_layout()
    out_path = GRAFIK_DIR / "Gambar_4_1_penjualan_harian.png"
    fig.savefig(out_path, dpi=DPI_EKSPOR, bbox_inches="tight")
    plt.close(fig)


def buat_gambar_4_2(cal: pd.DataFrame, rata2: float) -> pd.DataFrame:
    """Membuat Gambar 4.2 Rata-rata penjualan berdasarkan hari dalam seminggu."""
    ops = cal.loc[cal["is_operating"]].copy()
    ops["hari"] = [HARI_ID[d.weekday()] for d in ops.index]
    by_dow = ops.groupby("hari")["sales_actual"].agg(["count", "mean", "median", "std", "min", "max"]).reindex(HARI_ID)

    rata2_txt = format_angka_id(rata2, decimals=2)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))

    ax.axhline(
        rata2,
        color=WARNA_MERAH,
        ls="--",
        lw=1.2,
        label=f"Rata-rata keseluruhan ({rata2_txt} cup)",
        zorder=1,
    )
    bars = ax.bar(
        HARI_ID,
        by_dow["mean"].values,
        color=WARNA_BIRU,
        width=0.62,
        zorder=2,
    )

    for bar, val in zip(bars, by_dow["mean"].values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val - 2.0,
            format_angka_id(val, decimals=2),
            ha="center",
            va="top",
            color="white",
            fontsize=8.5,
        )

    ax.set_ylim(0, 62)
    ax.set_yticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel("Hari dalam seminggu")
    ax.set_ylabel("Rata-rata penjualan (cup)")

    ax.grid(axis="y", color=WARNA_GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=False)

    plt.tight_layout()
    out_path = GRAFIK_DIR / "Gambar_4_2_rata_rata_per_hari.png"
    fig.savefig(out_path, dpi=DPI_EKSPOR, bbox_inches="tight")
    plt.close(fig)
    return by_dow


def main() -> None:
    ensure_output_dirs()
    font_terpilih = setup_plot_style()
    print(f"[01_eksplorasi_data] Font grafik: {font_terpilih}")

    df_raw = load_main_dataset_raw()
    print(
        f"[01_eksplorasi_data] Baris terbaca (periode {TANGGAL_AWAL.date()} s.d. {TANGGAL_AKHIR.date()}): "
        f"{len(df_raw)} baris | kolom: {list(df_raw.columns)}"
    )

    full_idx = pd.date_range(TANGGAL_AWAL, TANGGAL_AKHIR, freq="D")
    src = df_raw.set_index("tanggal")

    cal = pd.DataFrame(index=full_idx)
    cal.index.name = "tanggal"
    cal["sales_actual"] = pd.to_numeric(src["jumlah_cup_raw"], errors="coerce").reindex(cal.index)
    cal["is_operating"] = True
    for tgl_libur in HARI_LIBUR_HISTORIS:
        cal.loc[tgl_libur, "sales_actual"] = np.nan
        cal.loc[tgl_libur, "is_operating"] = False

    rata2 = float(cal.loc[cal["is_operating"], "sales_actual"].mean())

    # Tabel 4.1
    tabel_4_1 = buat_tabel_4_1(cal)
    csv_4_1, xlsx_4_1 = save_table_outputs(
        tabel_4_1,
        stem="Tabel_4_1_statistik_deskriptif",
        title="Tabel 4.1 Statistik deskriptif jumlah penjualan harian es jeruk peras pada seluruh periode dan menurut bulan",
        left_align_cols=["Statistik"],
        col_widths={
            "Statistik": 28,
            "Seluruh periode": 18,
            "Agustus": 14,
            "September": 14,
            "Oktober": 14,
            "November": 14,
        },
    )

    print("\n=== TABEL 4.1 ===")
    print(tabel_4_1.to_string(index=False))

    # Gambar 4.1 dan Gambar 4.2
    buat_gambar_4_1(cal, rata2)
    by_dow = buat_gambar_4_2(cal, rata2)

    print("\n=== RATA-RATA PER HARI (GAMBAR 4.2) ===")
    print(by_dow[["count", "mean", "median", "std"]].round(2).to_string())
    print(f"\nTersimpan: {csv_4_1}")
    print(f"Tersimpan: {xlsx_4_1}")
    print(f"Tersimpan: {GRAFIK_DIR / 'Gambar_4_1_penjualan_harian.png'}")
    print(f"Tersimpan: {GRAFIK_DIR / 'Gambar_4_2_rata_rata_per_hari.png'}")


if __name__ == "__main__":
    main()
