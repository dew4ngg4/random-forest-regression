"""
02_preprocessing.py
Subbab 4.2: Hasil Pemeriksaan dan Pra-pemrosesan Data

Melakukan audit kelengkapan & validitas data utama (hanya kolom tanggal dan
jumlah cup, periode 11 Agustus - 24 November 2026), penanganan khusus hari tidak
beroperasi 19 November 2026 dengan imputasi 71 cup dari 12 November 2026
khusus untuk fitur historis, serta pembentukan fitur lag (1, 2, 3, 7) dan
one-hot encoding hari dalam seminggu.

Menghasilkan:
- Tabel 4.2 Ringkasan hasil pemeriksaan data penjualan (.csv dan .xlsx)
- Tabel 4.3 Penanganan data khusus (.csv dan .xlsx)
- Gambar 4.3 Penjualan aktual dan nilai imputasi pada 19 November 2026 (.png 300 DPI)
- Dataset hasil pra-pemrosesan: output/data/data_kalender.csv dan data_fitur.csv
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils_proyek import (
    BULAN_SINGKAT,
    DATA_DIR,
    DPI_EKSPOR,
    GRAFIK_DIR,
    HARI_ID,
    HARI_LIBUR_HISTORIS,
    LAGS,
    TANGGAL_AKHIR,
    TANGGAL_AWAL,
    WARNA_BIRU,
    WARNA_GRID,
    WARNA_MERAH,
    ensure_output_dirs,
    format_tanggal_id,
    load_main_dataset_raw,
    save_table_outputs,
    setup_plot_style,
)


def buat_tabel_4_2(df_raw: pd.DataFrame, full_idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Menyusun Tabel 4.2 Ringkasan hasil pemeriksaan data penjualan."""
    n_unparsed = int(df_raw["tanggal"].isna().sum())
    n_dups = int(df_raw.duplicated("tanggal", keep=False).sum())
    recorded_dates = set(df_raw["tanggal"].dropna())
    missing_dates = [d for d in full_idx if d not in recorded_dates]

    n_empty = int(df_raw["jumlah_cup_raw"].isna().sum())
    cup_num = pd.to_numeric(df_raw["jumlah_cup_raw"], errors="coerce")
    n_nonnum = int((cup_num.isna() & df_raw["jumlah_cup_raw"].notna()).sum())
    n_neg = int((cup_num < 0).sum())
    zero_dates = df_raw.loc[cup_num == 0, "tanggal"].tolist()

    if len(missing_dates) == 0:
        hasil_hilang = f"0 ({len(full_idx)} tanggal berurutan)"
    else:
        hasil_hilang = f"{len(missing_dates)} ({', '.join(format_tanggal_id(d) for d in missing_dates)})"

    if len(zero_dates) == 0:
        hasil_nol = "0"
    else:
        tgl_nol_str = ", ".join(format_tanggal_id(d) for d in zero_dates)
        hasil_nol = f"{len(zero_dates)} ({tgl_nol_str})"

    rows = [
        ("Tanggal yang tidak dapat dibaca", str(n_unparsed)),
        ("Tanggal duplikat", str(n_dups)),
        ("Tanggal yang hilang dalam rentang pengamatan", hasil_hilang),
        ("Nilai jumlah cup kosong", str(n_empty)),
        ("Nilai jumlah cup tidak berbentuk numerik", str(n_nonnum)),
        ("Nilai jumlah cup negatif", str(n_neg)),
        ("Nilai jumlah cup sama dengan nol", hasil_nol),
    ]
    return pd.DataFrame(rows, columns=["Aspek pemeriksaan", "Hasil"])


def buat_tabel_4_3(cal: pd.DataFrame) -> pd.DataFrame:
    """Menyusun Tabel 4.3 Penanganan data khusus (19 November 2026)."""
    rows = []
    for tgl_libur, tgl_sumber in HARI_LIBUR_HISTORIS.items():
        nilai_imp = int(round(float(cal.loc[tgl_libur, "sales_feature"])))
        nilai_raw = int(round(float(cal.loc[tgl_libur, "raw_excel_value"])))
        rows.append({
            "Tanggal": format_tanggal_id(tgl_libur),
            "Kondisi yang ditemukan": (
                f"Usaha tidak beroperasi karena keperluan pribadi pemilik, "
                f"yang ditunjukkan oleh catatan penjualan sebesar {nilai_raw} cup"
            ),
            "Penanganan": (
                f"Ditetapkan sebagai hari tidak beroperasi dan tidak menjadi target "
                f"sehingga diisi nilai imputasi {nilai_imp} cup "
                f"(dari {format_tanggal_id(tgl_sumber)}) untuk fitur historis"
            ),
            "Status data": (
                "Bukan penjualan aktual sehingga dikecualikan dari target dan "
                "imputasi hanya untuk fitur historis"
            ),
        })
    return pd.DataFrame(rows)


def buat_gambar_4_3(cal: pd.DataFrame) -> None:
    """Membuat Gambar 4.3 Penjualan aktual dan nilai imputasi pada 19 November 2026."""
    sub = cal.loc[pd.Timestamp("2026-11-05"):TANGGAL_AKHIR]
    fig, ax = plt.subplots(figsize=(8.0, 4.2))

    for tgl_libur, tgl_sumber in HARI_LIBUR_HISTORIS.items():
        nilai_imp = float(cal.loc[tgl_libur, "sales_feature"])
        ax.axvspan(
            tgl_libur - pd.Timedelta(days=0.45),
            tgl_libur + pd.Timedelta(days=0.45),
            color="#E8ECEF",
            zorder=0,
        )
        ax.text(
            tgl_libur,
            4.0,
            f"{tgl_libur.day} {BULAN_SINGKAT[tgl_libur.month - 1]}:\nusaha tidak\nberoperasi",
            ha="center",
            va="bottom",
            color="#555555",
            fontsize=7.5,
            zorder=2,
        )

    ax.plot(
        sub.index,
        sub["sales_actual"],
        "o-",
        color=WARNA_BIRU,
        lw=1.3,
        ms=3.8,
        label="Penjualan aktual (hari operasional)",
        zorder=3,
    )

    for tgl_libur, tgl_sumber in HARI_LIBUR_HISTORIS.items():
        nilai_imp = float(cal.loc[tgl_libur, "sales_feature"])
        ax.plot(
            [tgl_libur],
            [nilai_imp],
            marker="D",
            markersize=7.5,
            linestyle="None",
            markerfacecolor="white",
            markeredgecolor=WARNA_MERAH,
            markeredgewidth=1.6,
            label=f"Nilai imputasi {tgl_libur.day} {BULAN_SINGKAT[tgl_libur.month - 1]} ({int(round(nilai_imp))} cup), hanya untuk fitur",
            zorder=5,
        )
        ax.annotate(
            "",
            xy=(tgl_libur, nilai_imp),
            xytext=(tgl_sumber, nilai_imp),
            arrowprops=dict(
                arrowstyle="->",
                color=WARNA_MERAH,
                ls="--",
                lw=1.1,
                shrinkA=4,
                shrinkB=7,
            ),
            zorder=4,
        )
        tengah = tgl_sumber + (tgl_libur - tgl_sumber) / 2
        ax.text(
            tengah,
            nilai_imp + 3.0,
            f"disalin dari {tgl_sumber.day} {BULAN_SINGKAT[tgl_sumber.month - 1]}",
            ha="center",
            va="bottom",
            color=WARNA_MERAH,
            fontsize=8.5,
        )

    ticks = pd.date_range(pd.Timestamp("2026-11-05"), pd.Timestamp("2026-11-23"), freq="2D")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{d.day} {BULAN_SINGKAT[d.month - 1]}" for d in ticks])
    ax.set_xlim(pd.Timestamp("2026-11-04"), pd.Timestamp("2026-11-24") + pd.Timedelta(days=0.8))
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Tanggal (2026)")
    ax.set_ylabel("Jumlah cup")

    ax.grid(axis="y", color=WARNA_GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=False)

    plt.tight_layout()
    out_path = GRAFIK_DIR / "Gambar_4_3_imputasi_19_nov.png"
    fig.savefig(out_path, dpi=DPI_EKSPOR, bbox_inches="tight")
    plt.close(fig)


def bangun_fitur(cal: pd.DataFrame) -> pd.DataFrame:
    """Membentuk dataset fitur (lag 1, 2, 3, 7 dan one-hot encoding hari dalam seminggu)."""
    hist = cal["sales_feature"].to_dict()
    dow_cols = [f"hari_{h}" for h in HARI_ID]
    feature_cols = [f"lag_{k}" for k in LAGS] + dow_cols

    first_feat_date = cal.index.min() + pd.Timedelta(days=max(LAGS))
    rows = []
    for d in cal.index[cal.index >= first_feat_date]:
        r: dict[str, object] = {
            "tanggal": d,
            "target": cal.loc[d, "sales_actual"],
            "target_valid": bool(cal.loc[d, "is_operating"]),
        }
        for k in LAGS:
            r[f"lag_{k}"] = float(hist[d - pd.Timedelta(days=k)])
        for i, col in enumerate(dow_cols):
            r[col] = 1.0 if d.weekday() == i else 0.0
        rows.append(r)

    feat = pd.DataFrame(rows).set_index("tanggal")[["target", "target_valid"] + feature_cols]
    return feat


def main() -> None:
    ensure_output_dirs()
    setup_plot_style()

    df_raw = load_main_dataset_raw()
    full_idx = pd.date_range(TANGGAL_AWAL, TANGGAL_AKHIR, freq="D")

    # 1. Pemeriksaan data (Tabel 4.2)
    tabel_4_2 = buat_tabel_4_2(df_raw, full_idx)
    csv_4_2, xlsx_4_2 = save_table_outputs(
        tabel_4_2,
        stem="Tabel_4_2_ringkasan_pemeriksaan",
        title="Tabel 4.2 Ringkasan hasil pemeriksaan data penjualan",
        left_align_cols=["Aspek pemeriksaan"],
        col_widths={"Aspek pemeriksaan": 46, "Hasil": 28},
    )
    print("\n=== TABEL 4.2 ===")
    print(tabel_4_2.to_string(index=False))

    # 2. Kalender harian & penanganan data khusus (Tabel 4.3 & Gambar 4.3)
    src = df_raw.set_index("tanggal")
    cal = pd.DataFrame(index=full_idx)
    cal.index.name = "tanggal"
    cal["raw_excel_value"] = pd.to_numeric(src["jumlah_cup_raw"], errors="coerce").reindex(cal.index)
    cal["sales_actual"] = cal["raw_excel_value"].copy()
    cal["is_operating"] = True

    for tgl_libur in HARI_LIBUR_HISTORIS:
        cal.loc[tgl_libur, "sales_actual"] = np.nan
        cal.loc[tgl_libur, "is_operating"] = False

    unexpected = cal.index[cal["sales_actual"].isna() & cal["is_operating"]]
    if len(unexpected) or (cal["sales_actual"].dropna() < 0).any():
        raise ValueError(f"Ditemukan nilai tidak valid di luar hari libur: {list(unexpected.date)}")

    cal["sales_feature"] = cal["sales_actual"].copy()
    cal["is_imputed"] = False
    for tgl_libur, tgl_sumber in HARI_LIBUR_HISTORIS.items():
        val_sumber = cal.loc[tgl_sumber, "sales_actual"]
        if pd.isna(val_sumber):
            raise ValueError(f"Tanggal sumber imputasi {tgl_sumber.date()} tidak memiliki nilai aktual.")
        cal.loc[tgl_libur, "sales_feature"] = float(val_sumber)
        cal.loc[tgl_libur, "is_imputed"] = True

    cal["day_name"] = [HARI_ID[d.weekday()] for d in cal.index]
    cal["status_data"] = np.where(
        cal["is_operating"],
        "penjualan aktual",
        "hari tidak beroperasi + nilai imputasi",
    )

    tabel_4_3 = buat_tabel_4_3(cal)
    csv_4_3, xlsx_4_3 = save_table_outputs(
        tabel_4_3,
        stem="Tabel_4_3_penanganan_data_khusus",
        title="Tabel 4.3 Penanganan data khusus",
        col_widths={
            "Tanggal": 18,
            "Kondisi yang ditemukan": 36,
            "Penanganan": 38,
            "Status data": 30,
        },
    )
    print("\n=== TABEL 4.3 ===")
    print(tabel_4_3.to_string(index=False))

    buat_gambar_4_3(cal)

    # 3. Pembentukan fitur (Subbab 4.2.3)
    feat = bangun_fitur(cal)
    cal_out = DATA_DIR / "data_kalender.csv"
    feat_out = DATA_DIR / "data_fitur.csv"
    cal.reset_index().to_csv(cal_out, index=False, encoding="utf-8-sig")
    feat.reset_index().to_csv(feat_out, index=False, encoding="utf-8-sig")

    print("\n=== RINGKASAN PRA-PEMROSESAN (SUBBAB 4.2.3) ===")
    print(f"Total tanggal kalender : {len(cal)} ({cal.index.min().date()} s.d. {cal.index.max().date()})")
    print(f"Hari operasional       : {int(cal['is_operating'].sum())}")
    print(f"Hari tidak beroperasi  : {int((~cal['is_operating']).sum())} (imputasi: {int(cal['is_imputed'].sum())})")
    print(f"Baris dataset fitur    : {len(feat)} ({feat.index.min().date()} s.d. {feat.index.max().date()})")
    print(f"Target valid           : {int(feat['target_valid'].sum())}")
    print(f"Target tidak valid     : {int((~feat['target_valid']).sum())}")
    print(f"\nTersimpan: {csv_4_2}")
    print(f"Tersimpan: {xlsx_4_2}")
    print(f"Tersimpan: {csv_4_3}")
    print(f"Tersimpan: {xlsx_4_3}")
    print(f"Tersimpan: {GRAFIK_DIR / 'Gambar_4_3_imputasi_19_nov.png'}")
    print(f"Tersimpan: {cal_out}")
    print(f"Tersimpan: {feat_out}")


if __name__ == "__main__":
    main()
