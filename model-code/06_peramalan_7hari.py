"""
06_peramalan_7hari.py
Subbab 4.7 & 4.8: Hasil Peramalan Penjualan Tujuh Hari ke Depan dan Evaluasi Pasca-Peramalan

Urutan ketat:
1. Melatih ulang model akhir (Random Forest Regression dengan parameter terbaik)
   menggunakan seluruh 98 observasi bertarget valid hingga 24 November 2026.
2. Melakukan recursive forecasting 7 hari (25 November - 1 Desember 2026) tanpa
   menggunakan dataset tambahan.xlsx -> Tabel 4.19, Tabel 4.20, Gambar 4.11.
3. Menjalankan uji kepekaan imputasi 19 November diganti menjadi 53 cup (Subbab 4.7.4).
4. BARU pada tahap akhir (Subbab 4.7.5), memuat dataset tambahan.xlsx (hanya
   kolom tanggal dan jumlah cup) untuk membandingkan hasil ramalan dengan
   penjualan aktual -> Tabel 4.21 & Gambar 4.12.
5. Subbab 4.8.4: Menghitung rata-rata selisih mutlak menurut urutan hari peramalan
   ke-1 s.d. ke-7 pada data uji -> Tabel 4.22.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from utils_proyek import (
    ADDITIONAL_DATASET_PATH,
    BULAN_PANJANG,
    BULAN_SINGKAT,
    DATA_DIR,
    DPI_EKSPOR,
    GRAFIK_DIR,
    HARI_ID,
    HARI_LIBUR_HISTORIS,
    LAGS,
    TAHUN_DATA,
    WARNA_BIRU,
    WARNA_GRID,
    WARNA_MERAH,
    ensure_output_dirs,
    format_angka_id,
    parse_tanggal_id,
    save_table_outputs,
    setup_plot_style,
)

DOW_COLS = [f"hari_{h}" for h in HARI_ID]
FEATURE_COLS = [f"lag_{k}" for k in LAGS] + DOW_COLS
HORIZON = 7


def feature_vector_from_hist(date: pd.Timestamp, hist: dict[pd.Timestamp, float]) -> dict[str, float]:
    """Membentuk vektor 11 fitur untuk `date` hanya dari riwayat < date."""
    row = {f"lag_{k}": float(hist[date - pd.Timedelta(days=k)]) for k in LAGS}
    for i, col in enumerate(DOW_COLS):
        row[col] = 1.0 if date.weekday() == i else 0.0
    return row


def build_feature_df(cal: pd.DataFrame) -> pd.DataFrame:
    """Membentuk ulang DataFrame fitur dari kalender (untuk uji kepekaan imputasi)."""
    hist = cal["sales_feature"].to_dict()
    first_feat_date = cal.index.min() + pd.Timedelta(days=max(LAGS))
    rows = []
    for d in cal.index[cal.index >= first_feat_date]:
        r: dict[str, object] = {
            "tanggal": d,
            "target": cal.loc[d, "sales_actual"],
            "target_valid": bool(cal.loc[d, "is_operating"]),
        }
        r.update(feature_vector_from_hist(d, hist))
        rows.append(r)
    return pd.DataFrame(rows).set_index("tanggal")[["target", "target_valid"] + FEATURE_COLS]


def run_7day_recursive_forecast(
    cal: pd.DataFrame,
    feat: pd.DataFrame,
    best_params: dict[str, object],
    seed: int,
) -> pd.DataFrame:
    """Melatih model akhir pada seluruh 98 target valid dan meramalkan 7 hari ke depan."""
    fs = cal.index.max() + pd.Timedelta(days=1)
    tr = feat[(feat.index < fs) & feat["target_valid"]]
    assert len(tr) == 98, f"Seharusnya 98 target valid, ditemukan {len(tr)}."

    model = RandomForestRegressor(**best_params, random_state=seed, n_jobs=1)
    model.fit(tr[FEATURE_COLS], tr["target"])

    hist = cal["sales_feature"].to_dict()
    imputed_dates = set(cal.index[cal["is_imputed"]])
    predicted_dates: set[pd.Timestamp] = set()

    f_dates = pd.date_range(fs, periods=HORIZON, freq="D")
    rows = []
    for d in f_dates:
        x = pd.DataFrame([feature_vector_from_hist(d, hist)])[FEATURE_COLS]
        pred = float(model.predict(x)[0])

        lag_info: dict[str, object] = {}
        for k in LAGS:
            lag_d = d - pd.Timedelta(days=k)
            val = float(hist[lag_d])
            lag_info[f"lag_{k}_val"] = val
            if lag_d in predicted_dates:
                lag_info[f"lag_{k}_src"] = "pred"
            elif lag_d in imputed_dates:
                lag_info[f"lag_{k}_src"] = "imp"
            else:
                lag_info[f"lag_{k}_src"] = "act"

        hist[d] = pred
        predicted_dates.add(d)
        rows.append({
            "tanggal": d,
            "hari": HARI_ID[d.weekday()],
            **lag_info,
            "prediksi": pred,
            "dibulatkan": int(round(pred)),
        })

    return pd.DataFrame(rows)


def load_dataset_tambahan(path: Path = ADDITIONAL_DATASET_PATH) -> pd.DataFrame:
    """
    HANYA dipanggil pada tahap akhir (Subbab 4.7.5) untuk membaca
    dataset tambahan.xlsx (tanpa header: kolom 0 = tanggal, kolom 3 = jumlah cup).
    Kolom pengeluaran dan pemasukan diabaikan.
    """
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.active
    rows = []
    for r in range(1, ws.max_row + 1):
        raw_tgl = ws.cell(r, 1).value
        raw_cup = ws.cell(r, 4).value
        if raw_tgl is None:
            continue
        ts = parse_tanggal_id(raw_tgl, TAHUN_DATA)
        rows.append({
            "tanggal": ts,
            "aktual": int(round(float(raw_cup))),
        })
    return pd.DataFrame(rows).sort_values("tanggal").reset_index(drop=True)


def fmt_lag_cell(val: float, src: str) -> str:
    """Memformat sel nilai lag pada Tabel 4.19."""
    if src == "pred":
        return f"{format_angka_id(val, decimals=2)} (p)"
    if src == "imp":
        return f"{format_angka_id(val, decimals=0)} (imp.)"
    return format_angka_id(val, decimals=0)


def buat_gambar_4_11(cal: pd.DataFrame, fc_df: pd.DataFrame) -> None:
    """Membuat Gambar 4.11 Data penjualan aktual (28 hari terakhir) dan hasil peramalan tujuh hari."""
    tail = cal.tail(28)
    fig, ax = plt.subplots(figsize=(8.6, 4.3))

    for tgl_libur in HARI_LIBUR_HISTORIS:
        ax.axvspan(
            tgl_libur - pd.Timedelta(days=0.45),
            tgl_libur + pd.Timedelta(days=0.45),
            color="#E5E7E9",
            zorder=0,
        )
        ax.text(
            tgl_libur,
            2.5,
            f"{tgl_libur.day} {BULAN_SINGKAT[tgl_libur.month - 1]}:\nlibur",
            ha="center",
            va="bottom",
            color="#555555",
            fontsize=7.3,
            zorder=2,
        )

    ax.axvline(pd.Timestamp("2026-11-25"), color="#888888", ls=":", lw=1.0, zorder=1)
    ax.text(
        pd.Timestamp("2026-11-28"),
        63.0,
        "Periode peramalan",
        ha="center",
        va="bottom",
        color="#666666",
        fontsize=8.3,
    )

    ax.plot(
        tail.index,
        tail["sales_actual"],
        "o-",
        color=WARNA_BIRU,
        lw=1.3,
        ms=3.5,
        label="Penjualan aktual (28 hari terakhir)",
        zorder=3,
    )
    ax.plot(
        fc_df["tanggal"],
        fc_df["prediksi"],
        "s--",
        color=WARNA_MERAH,
        lw=1.3,
        ms=3.6,
        label="Hasil peramalan",
        zorder=4,
    )

    for r in fc_df.itertuples(index=False):
        ax.text(
            r.tanggal,
            r.prediksi + 2.4,
            str(r.dibulatkan),
            ha="center",
            va="bottom",
            color=WARNA_MERAH,
            fontsize=8.2,
        )

    ticks = pd.date_range(pd.Timestamp("2026-10-28"), pd.Timestamp("2026-11-25"), freq="7D")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{d.day} {BULAN_SINGKAT[d.month - 1]}" for d in ticks])
    ax.set_xlim(pd.Timestamp("2026-10-27"), pd.Timestamp("2026-12-02"))
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Tanggal (2026)")
    ax.set_ylabel("Jumlah cup")

    ax.grid(axis="y", color=WARNA_GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=9.2)

    plt.tight_layout()
    fig.savefig(GRAFIK_DIR / "Gambar_4_11_aktual_dan_peramalan_7hari.png", dpi=DPI_EKSPOR, bbox_inches="tight")
    plt.close(fig)


def buat_gambar_4_12(comp_df: pd.DataFrame) -> None:
    """Membuat Gambar 4.12 Penjualan aktual dan prediksi Random Forest Regression (25 Nov - 1 Des)."""
    fig, ax = plt.subplots(figsize=(7.8, 4.1))

    ax.plot(
        comp_df["tanggal"],
        comp_df["aktual"],
        "o-",
        color=WARNA_BIRU,
        lw=1.3,
        ms=3.8,
        label="Penjualan aktual",
        zorder=3,
    )
    ax.plot(
        comp_df["tanggal"],
        comp_df["prediksi_bulat"],
        "s--",
        color=WARNA_MERAH,
        lw=1.3,
        ms=3.8,
        label="Random Forest Regression",
        zorder=4,
    )

    for r in comp_df.itertuples(index=False):
        ax.text(
            r.tanggal,
            r.prediksi_bulat + 1.8,
            str(r.prediksi_bulat),
            ha="center",
            va="bottom",
            color=WARNA_MERAH,
            fontsize=8.3,
        )
        offset_y = -2.2 if r.aktual > 6 else -2.0
        ax.text(
            r.tanggal,
            r.aktual + offset_y,
            str(r.aktual),
            ha="center",
            va="top",
            color=WARNA_BIRU,
            fontsize=8.3,
        )

    ax.set_xticks(comp_df["tanggal"])
    ax.set_xticklabels([f"{d.day} {BULAN_SINGKAT[d.month - 1]}" for d in comp_df["tanggal"]])
    ax.set_xlim(comp_df["tanggal"].min() - pd.Timedelta(days=0.35), comp_df["tanggal"].max() + pd.Timedelta(days=0.35))
    ax.set_ylim(0, 60)
    ax.set_yticks([0, 10, 20, 30, 40, 50, 60])
    ax.set_xlabel("Tanggal (2026)")
    ax.set_ylabel("Jumlah cup")

    ax.grid(axis="y", color=WARNA_GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, frameon=False)

    plt.tight_layout()
    fig.savefig(GRAFIK_DIR / "Gambar_4_12_aktual_vs_peramalan_7hari.png", dpi=DPI_EKSPOR, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_output_dirs()
    setup_plot_style()

    cal = pd.read_csv(DATA_DIR / "data_kalender.csv", parse_dates=["tanggal"]).set_index("tanggal")
    cal["is_operating"] = cal["is_operating"].astype(bool)
    cal["is_imputed"] = cal["is_imputed"].astype(bool)

    feat = pd.read_csv(DATA_DIR / "data_fitur.csv", parse_dates=["tanggal"]).set_index("tanggal")
    feat["target_valid"] = feat["target_valid"].astype(bool)

    best_info = json.loads((DATA_DIR / "best_params.json").read_text(encoding="utf-8"))
    best_params = best_info["best_params"]
    seed = int(best_info["random_state"])

    # 1. Peramalan 7 hari ke depan (25 Nov - 1 Des 2026) TANPA dataset tambahan
    fc_df = run_7day_recursive_forecast(cal, feat, best_params, seed)

    # Tabel 4.19
    rows_4_19 = []
    for r in fc_df.itertuples(index=False):
        rows_4_19.append({
            "Tanggal": f"{r.tanggal.day} {BULAN_PANJANG[r.tanggal.month - 1]}",
            "Y(t - 1)": fmt_lag_cell(r.lag_1_val, r.lag_1_src),
            "Y(t - 2)": fmt_lag_cell(r.lag_2_val, r.lag_2_src),
            "Y(t - 3)": fmt_lag_cell(r.lag_3_val, r.lag_3_src),
            "Y(t - 7)": fmt_lag_cell(r.lag_7_val, r.lag_7_src),
            "Prediksi": format_angka_id(r.prediksi, decimals=2),
        })
    tabel_4_19 = pd.DataFrame(rows_4_19)
    save_table_outputs(
        tabel_4_19,
        stem="Tabel_4_19_nilai_lag_rekursif",
        title="Tabel 4.19 Nilai fitur lag pada proses peramalan rekursif",
    )

    # Tabel 4.20
    rows_4_20 = []
    for r in fc_df.itertuples(index=False):
        rows_4_20.append({
            "Tanggal": f"{r.tanggal.day} {BULAN_PANJANG[r.tanggal.month - 1]}",
            "Hari": r.hari,
            "Prediksi (cup)": format_angka_id(r.prediksi, decimals=2),
            "Dibulatkan (cup)": str(r.dibulatkan),
        })
    rows_4_20.append({
        "Tanggal": "Total",
        "Hari": "",
        "Prediksi (cup)": format_angka_id(float(fc_df["prediksi"].round(2).sum()), decimals=2),
        "Dibulatkan (cup)": str(int(fc_df["dibulatkan"].sum())),
    })
    tabel_4_20 = pd.DataFrame(rows_4_20)
    save_table_outputs(
        tabel_4_20,
        stem="Tabel_4_20_hasil_peramalan_7hari",
        title="Tabel 4.20 Hasil peramalan penjualan 25 November–1 Desember 2026",
    )

    buat_gambar_4_11(cal, fc_df)

    # 2. Uji kepekaan imputasi 19 Nov -> 53 cup (Subbab 4.7.4)
    cal_53 = cal.copy()
    cal_53.loc[pd.Timestamp("2026-11-19"), "sales_feature"] = 53.0
    feat_53 = build_feature_df(cal_53)
    fc_53 = run_7day_recursive_forecast(cal_53, feat_53, best_params, seed)

    sens_df = pd.DataFrame({
        "Tanggal": [f"{d.day} {BULAN_PANJANG[d.month - 1]}" for d in fc_df["tanggal"]],
        "Prediksi imputasi 71": fc_df["prediksi"].round(2),
        "Prediksi imputasi 53": fc_53["prediksi"].round(2),
        "Selisih mutlak": (fc_53["prediksi"] - fc_df["prediksi"]).abs().round(2),
    })

    # 3. TAHAP AKHIR (Subbab 4.7.5): Memuat dataset tambahan.xlsx untuk evaluasi aktual
    df_tambahan = load_dataset_tambahan(ADDITIONAL_DATASET_PATH)
    comp = fc_df[["tanggal", "hari", "prediksi", "dibulatkan"]].merge(
        df_tambahan, on="tanggal", how="inner"
    )
    comp = comp.rename(columns={"dibulatkan": "prediksi_bulat"})
    comp["selisih_mutlak"] = (comp["aktual"] - comp["prediksi_bulat"]).abs()

    rows_4_21 = []
    for r in comp.itertuples(index=False):
        rows_4_21.append({
            "Tanggal": f"{r.tanggal.day} {BULAN_PANJANG[r.tanggal.month - 1]}",
            "Hari": r.hari,
            "Aktual (cup)": str(r.aktual),
            "Prediksi (cup)": str(r.prediksi_bulat),
            "Selisih mutlak (cup)": str(r.selisih_mutlak),
        })
    rows_4_21.append({
        "Tanggal": "Total",
        "Hari": "",
        "Aktual (cup)": str(int(comp["aktual"].sum())),
        "Prediksi (cup)": str(int(comp["prediksi_bulat"].sum())),
        "Selisih mutlak (cup)": str(int(comp["selisih_mutlak"].sum())),
    })
    tabel_4_21 = pd.DataFrame(rows_4_21)
    save_table_outputs(
        tabel_4_21,
        stem="Tabel_4_21_perbandingan_aktual_ramalan",
        title="Tabel 4.21 Penjualan aktual dan prediksi Random Forest Regression",
    )

    buat_gambar_4_12(comp)

    # 4. Subbab 4.8.4: Rata-rata selisih mutlak menurut urutan hari peramalan ke-1 s.d. ke-7 (Tabel 4.22)
    eval_uji = pd.read_csv(DATA_DIR / "evaluasi_prediksi_uji.csv", parse_dates=["tanggal"])
    eval_uji = eval_uji[eval_uji["operasional"].astype(bool)].copy()
    eval_uji["abs_err"] = (eval_uji["aktual"] - eval_uji["rf_prediksi"]).abs()

    by_step = eval_uji.groupby("hari_ke")["abs_err"].agg(["mean", "count"]).reindex(range(1, HORIZON + 1))
    row_err = {"Hari ke-": "Rata-rata selisih mutlak (cup)"}
    row_cnt = {"Hari ke-": "Banyak observasi"}
    for h_ke in range(1, HORIZON + 1):
        row_err[str(h_ke)] = format_angka_id(float(by_step.loc[h_ke, "mean"]), decimals=2)
        row_cnt[str(h_ke)] = str(int(by_step.loc[h_ke, "count"]))
    tabel_4_22 = pd.DataFrame([row_err, row_cnt])
    save_table_outputs(
        tabel_4_22,
        stem="Tabel_4_22_error_urutan_hari",
        title="Tabel 4.22 Rata-rata selisih mutlak menurut urutan hari peramalan",
        col_widths={"Hari ke-": 30, **{str(k): 10 for k in range(1, HORIZON + 1)}},
    )

    print("\n=== TABEL 4.19 ===")
    print(tabel_4_19.to_string(index=False))
    print("\n=== TABEL 4.20 ===")
    print(tabel_4_20.to_string(index=False))
    print("\n=== UJI KEPEKAAN IMPUTASI 53 CUP (SUBBAB 4.7.4) ===")
    print(sens_df.to_string(index=False))
    print("\n=== TABEL 4.21 (EVALUASI AKTUAL DATASET TAMBAHAN - SUBBAB 4.7.5) ===")
    print(tabel_4_21.to_string(index=False))
    print("\n=== TABEL 4.22 (ERROR PER URUTAN HARI - SUBBAB 4.8.4) ===")
    print(tabel_4_22.to_string(index=False))


if __name__ == "__main__":
    main()
