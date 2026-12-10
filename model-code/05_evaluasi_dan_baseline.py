"""
05_evaluasi_dan_baseline.py
Subbab 4.5 & 4.6: Hasil Evaluasi Model dan Perbandingan dengan Baseline

Membaca data kalender, data fitur, dan parameter terbaik (tanpa menyentuh
dataset tambahan.xlsx), lalu:
- Evaluasi model pada data latih (1 langkah, n=78) dan data uji secara rekursif
  pada 3 jendela evaluasi (titik awal 4, 11, 18 November 2026) dengan melatih
  ulang model di setiap titik awal -> Tabel 4.11, Tabel 4.12, Tabel 4.13, Gambar 4.8
- Perbandingan dengan Seasonal Naive periode 7 -> Tabel 4.14, Gambar 4.9, Tabel 4.15,
  Tabel 4.16, Gambar 4.10
- Pemeriksaan tambahan rata-rata historis -> Tabel 4.17
- Uji kepekaan (prediksi 1 hari dengan lag historis & imputasi diganti 53 cup) -> Tabel 4.18
- Menyimpan rincian prediksi data uji (output/data/evaluasi_prediksi_uji.csv)
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from utils_proyek import (
    BULAN_PANJANG,
    BULAN_SINGKAT,
    DATA_DIR,
    DPI_EKSPOR,
    GRAFIK_DIR,
    HARI_ID,
    HARI_LIBUR_HISTORIS,
    LAGS,
    WARNA_BIRU,
    WARNA_GRID,
    WARNA_MERAH,
    ensure_output_dirs,
    format_angka_id,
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


def recursive_forecast(
    model: RandomForestRegressor,
    origin: pd.Timestamp,
    dates: pd.DatetimeIndex,
    hist_all: dict[pd.Timestamp, float],
    closed_hist: set[pd.Timestamp],
) -> pd.DataFrame:
    """Melakukan peramalan rekursif pada `dates` hanya memakai riwayat < `origin`."""
    hist = {k: v for k, v in hist_all.items() if k < origin}
    out = []
    for d in dates:
        if d in closed_hist:
            hist[d] = hist_all[d]
            out.append((d, False, np.nan))
        else:
            x = pd.DataFrame([feature_vector_from_hist(d, hist)])[FEATURE_COLS]
            pred = float(model.predict(x)[0])
            hist[d] = pred
            out.append((d, True, pred))
    return pd.DataFrame(out, columns=["tanggal", "operasional", "prediksi"]).set_index("tanggal")


def compute_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> dict[str, float]:
    """Menghitung n, MAE, RMSE, n_MAPE, dan MAPE (%) sesuai Subbab 2.9 & 4.5."""
    y = np.asarray(y_true, dtype=float)
    yhat = np.asarray(y_pred, dtype=float)
    err = y - yhat
    pos = y > 0
    return {
        "n": int(len(y)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "n_MAPE": int(pos.sum()),
        "MAPE": float(100.0 * np.mean(np.abs(err[pos] / y[pos]))),
    }


def fit_before(
    feat: pd.DataFrame,
    origin: pd.Timestamp,
    best_params: dict[str, object],
    seed: int,
) -> RandomForestRegressor:
    """Melatih RandomForestRegressor pada observasi bertarget valid sebelum `origin`."""
    tr = feat[(feat.index < origin) & feat["target_valid"]]
    model = RandomForestRegressor(**best_params, random_state=seed, n_jobs=1)
    model.fit(tr[FEATURE_COLS], tr["target"])
    return model


def build_feature_df(cal: pd.DataFrame) -> pd.DataFrame:
    """Membentuk ulang DataFrame fitur dari kalender (dipakai juga pada uji kepekaan imputasi)."""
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


def eval_test_windows(
    cal: pd.DataFrame,
    feat: pd.DataFrame,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    best_params: dict[str, object],
    seed: int,
) -> pd.DataFrame:
    """Menjalankan evaluasi 3 jendela pada data uji (RF rekursif, RF 1-hari, Seasonal Naive, Rata-rata historis)."""
    hist_all = cal["sales_feature"].to_dict()
    closed_hist = set(HARI_LIBUR_HISTORIS.keys())
    origins = list(pd.date_range(test_start, test_end, freq=f"{HORIZON}D"))

    recs = []
    for w, origin in enumerate(origins, start=1):
        dates = pd.date_range(origin, min(origin + pd.Timedelta(days=HORIZON - 1), test_end), freq="D")
        m_w = fit_before(feat, origin, best_params, seed)
        pred_rec = recursive_forecast(m_w, origin, dates, hist_all, closed_hist)

        # Prediksi 1 hari ke depan dengan lag historis (uji kepekaan)
        x_1step = feat.loc[dates, FEATURE_COLS]
        pred_1step = m_w.predict(x_1step)

        # Rata-rata historis operasional sebelum titik awal jendela
        hist_mean = float(cal.loc[(cal.index < origin) & cal["is_operating"], "sales_actual"].mean())

        for idx_step, d in enumerate(dates, start=1):
            is_op = bool(cal.loc[d, "is_operating"])
            recs.append({
                "jendela": w,
                "hari_ke": idx_step,
                "titik_awal": origin,
                "tanggal": d,
                "hari": HARI_ID[d.weekday()],
                "operasional": is_op,
                "aktual": float(cal.loc[d, "sales_actual"]) if is_op else np.nan,
                "rf_prediksi": float(pred_rec.loc[d, "prediksi"]) if is_op else np.nan,
                "rf_1step_prediksi": float(pred_1step[idx_step - 1]) if is_op else np.nan,
                "sn_prediksi": float(hist_all[d - pd.Timedelta(days=7)]) if is_op else np.nan,
                "mean_hist_prediksi": hist_mean if is_op else np.nan,
            })

    return pd.DataFrame(recs)


def plot_test_series(
    pred_all: pd.DataFrame,
    out_name: str,
    include_sn: bool = False,
) -> None:
    """Membuat Gambar 4.8 (aktual vs RF) dan Gambar 4.10 (aktual vs RF vs Seasonal Naive)."""
    fig, ax = plt.subplots(figsize=(8.6, 4.3))

    # Pita abu-abu pada 19 Nov yang tidak dievaluasi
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
            f"{tgl_libur.day} {BULAN_SINGKAT[tgl_libur.month - 1]}:\ntidak\ndievaluasi",
            ha="center",
            va="bottom",
            color="#555555",
            fontsize=7.3,
            zorder=2,
        )

    # Garis pemisah antarjendela
    sep_dates = [pd.Timestamp("2026-11-10") + pd.Timedelta(hours=12), pd.Timestamp("2026-11-17") + pd.Timedelta(hours=12)]
    for sep in sep_dates:
        ax.axvline(sep, color="#888888", ls=":", lw=1.0, zorder=1)

    jendela_centers = [
        (pd.Timestamp("2026-11-07"), "Jendela 1"),
        (pd.Timestamp("2026-11-14"), "Jendela 2"),
        (pd.Timestamp("2026-11-21"), "Jendela 3"),
    ]
    for c_date, c_lbl in jendela_centers:
        ax.text(c_date, 99.5, c_lbl, ha="center", va="bottom", color="#666666", fontsize=8.3)

    ax.plot(
        pred_all["tanggal"],
        pred_all["aktual"],
        "o-",
        color=WARNA_BIRU,
        lw=1.3,
        ms=3.6,
        label="Aktual",
        zorder=4,
    )
    ax.plot(
        pred_all["tanggal"],
        pred_all["rf_prediksi"],
        "s--",
        color=WARNA_MERAH,
        lw=1.3,
        ms=3.6,
        label="Prediksi Random Forest Regression" if not include_sn else "Random Forest Regression",
        zorder=5,
    )

    if include_sn:
        ax.plot(
            pred_all["tanggal"],
            pred_all["sn_prediksi"],
            "^:",
            color="#7F8C8D",
            lw=1.2,
            ms=3.8,
            label="Seasonal naive",
            zorder=3,
        )

    ticks = pd.date_range(pd.Timestamp("2026-11-04"), pd.Timestamp("2026-11-24"), freq="2D")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{d.day} {BULAN_SINGKAT[d.month - 1]}" for d in ticks])
    ax.set_xlim(pd.Timestamp("2026-11-03") + pd.Timedelta(hours=4), pd.Timestamp("2026-11-24") + pd.Timedelta(hours=20))
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Tanggal (2026)")
    ax.set_ylabel("Jumlah cup")

    ax.grid(axis="y", color=WARNA_GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=3 if include_sn else 2, frameon=False, fontsize=9.0)

    plt.tight_layout()
    fig.savefig(GRAFIK_DIR / out_name, dpi=DPI_EKSPOR, bbox_inches="tight")
    plt.close(fig)


def buat_gambar_4_9(m_rf: dict[str, float], m_sn: dict[str, float]) -> None:
    """Membuat Gambar 4.9 Perbandingan nilai MAE, RMSE, dan MAPE pada data uji."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.2, 4.1), gridspec_kw={"width_ratios": [2.0, 1.15]}
    )

    w = 0.34
    x1 = np.array([0, 1])
    rf_cup = [m_rf["MAE"], m_rf["RMSE"]]
    sn_cup = [m_sn["MAE"], m_sn["RMSE"]]

    b1 = ax1.bar(x1 - w / 2, rf_cup, width=w, color=WARNA_BIRU, label="Random Forest Regression", zorder=2)
    b2 = ax1.bar(x1 + w / 2, sn_cup, width=w, color="#A6ACAF", label="Seasonal naive (periode 7)", zorder=2)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.6,
                format_angka_id(h, decimals=2),
                ha="center",
                va="bottom",
                fontsize=8.3,
            )

    ax1.set_xticks(x1)
    ax1.set_xticklabels(["MAE", "RMSE"])
    ax1.set_xlim(-0.5, 1.5)
    ax1.set_ylim(0, 35.5)
    ax1.set_yticks([0, 5, 10, 15, 20, 25, 30, 35])
    ax1.set_ylabel("Kesalahan (cup)")
    ax1.grid(axis="y", color=WARNA_GRID, lw=0.8)
    ax1.grid(axis="x", visible=False)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    x2 = np.array([0])
    b3 = ax2.bar(x2 - w / 2, [m_rf["MAPE"]], width=w, color=WARNA_BIRU, zorder=2)
    b4 = ax2.bar(x2 + w / 2, [m_sn["MAPE"]], width=w, color="#A6ACAF", zorder=2)

    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.1,
                format_angka_id(h, decimals=2),
                ha="center",
                va="bottom",
                fontsize=8.3,
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["MAPE"])
    ax2.set_xlim(-0.55, 0.55)
    ax2.set_ylim(0, 66)
    ax2.set_yticks([0, 10, 20, 30, 40, 50, 60])
    ax2.set_ylabel("Kesalahan (%)")
    ax2.grid(axis="y", color=WARNA_GRID, lw=0.8)
    ax2.grid(axis="x", visible=False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.53, 1.01))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(GRAFIK_DIR / "Gambar_4_9_perbandingan_metrik_uji.png", dpi=DPI_EKSPOR, bbox_inches="tight")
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
    test_start = pd.Timestamp(best_info["test_start"])
    test_end = pd.Timestamp(best_info["test_end"])

    # 1. Evaluasi Data Latih (1 langkah)
    train_df = feat[(feat.index < test_start) & feat["target_valid"]]
    model_train = fit_before(feat, test_start, best_params, seed)
    pred_train = model_train.predict(train_df[FEATURE_COLS])
    m_train = compute_metrics(train_df["target"], pred_train)

    # 2. Evaluasi Data Uji (3 jendela rekursif, refit di tiap titik awal)
    pred_all = eval_test_windows(cal, feat, test_start, test_end, best_params, seed)
    ev = pred_all[pred_all["operasional"]].copy()

    m_test_rf = compute_metrics(ev["aktual"], ev["rf_prediksi"])
    m_test_sn = compute_metrics(ev["aktual"], ev["sn_prediksi"])
    m_test_hist = compute_metrics(ev["aktual"], ev["mean_hist_prediksi"])
    m_test_1step = compute_metrics(ev["aktual"], ev["rf_1step_prediksi"])

    # Tabel 4.11
    tabel_4_11 = pd.DataFrame([
        {
            "Bagian data": "Data latih",
            "Skema prediksi": "Satu hari",
            "n": str(m_train["n"]),
            "MAE (cup)": format_angka_id(m_train["MAE"], decimals=2),
            "RMSE (cup)": format_angka_id(m_train["RMSE"], decimals=2),
            "MAPE (%)": format_angka_id(m_train["MAPE"], decimals=2),
        },
        {
            "Bagian data": "Data uji",
            "Skema prediksi": "Rekursif",
            "n": str(m_test_rf["n"]),
            "MAE (cup)": format_angka_id(m_test_rf["MAE"], decimals=2),
            "RMSE (cup)": format_angka_id(m_test_rf["RMSE"], decimals=2),
            "MAPE (%)": format_angka_id(m_test_rf["MAPE"], decimals=2),
        },
    ])
    save_table_outputs(
        tabel_4_11,
        stem="Tabel_4_11_evaluasi_latih_uji",
        title="Tabel 4.11 Hasil evaluasi model pada data latih, validasi, dan data uji",
    )

    # Tabel 4.12
    rows_4_12 = []
    for r in pred_all.itertuples(index=False):
        tgl_str = f"{r.tanggal.day} {BULAN_PANJANG[r.tanggal.month - 1]}"
        if not r.operasional:
            rows_4_12.append({
                "Tanggal": tgl_str,
                "Jendela": str(r.jendela),
                "Aktual": "–",
                "Prediksi": "–",
                "Selisih (aktual - prediksi)": "tidak dievaluasi",
                "Selisih mutlak": "–",
            })
        else:
            selisih = r.aktual - r.rf_prediksi
            rows_4_12.append({
                "Tanggal": tgl_str,
                "Jendela": str(r.jendela),
                "Aktual": format_angka_id(r.aktual, decimals=0),
                "Prediksi": format_angka_id(r.rf_prediksi, decimals=2),
                "Selisih (aktual - prediksi)": format_angka_id(selisih, decimals=2),
                "Selisih mutlak": format_angka_id(abs(selisih), decimals=2),
            })
    tabel_4_12 = pd.DataFrame(rows_4_12)
    save_table_outputs(
        tabel_4_12,
        stem="Tabel_4_12_aktual_dan_prediksi_uji",
        title="Tabel 4.12 Nilai aktual dan prediksi pada data uji",
        col_widths={
            "Tanggal": 16, "Jendela": 10, "Aktual": 10, "Prediksi": 12,
            "Selisih (aktual - prediksi)": 26, "Selisih mutlak": 16,
        },
    )

    # Tabel 4.13 & Tabel 4.16
    periode_lbl = {
        1: "4–10 November",
        2: "11–17 November",
        3: "18–24 November",
    }
    rows_4_13 = []
    rows_4_16 = []
    for w, g in ev.groupby("jendela"):
        m_w_rf = compute_metrics(g["aktual"], g["rf_prediksi"])
        m_w_sn = compute_metrics(g["aktual"], g["sn_prediksi"])
        rf_closer = int((np.abs(g["aktual"] - g["rf_prediksi"]) < np.abs(g["aktual"] - g["sn_prediksi"])).sum())

        rows_4_13.append({
            "Jendela": str(w),
            "Periode": periode_lbl[w],
            "n": str(m_w_rf["n"]),
            "MAE (cup)": format_angka_id(m_w_rf["MAE"], decimals=2),
            "RMSE (cup)": format_angka_id(m_w_rf["RMSE"], decimals=2),
            "MAPE (%)": format_angka_id(m_w_rf["MAPE"], decimals=2),
        })
        rows_4_16.append({
            "Jendela": periode_lbl[w],
            "Metode": "Random Forest",
            "MAE (cup)": format_angka_id(m_w_rf["MAE"], decimals=2),
            "RMSE (cup)": format_angka_id(m_w_rf["RMSE"], decimals=2),
            "MAPE (%)": format_angka_id(m_w_rf["MAPE"], decimals=2),
            "Tanggal RF lebih dekat": f"{rf_closer} dari {m_w_rf['n']}",
        })
        rows_4_16.append({
            "Jendela": periode_lbl[w],
            "Metode": "Seasonal naive",
            "MAE (cup)": format_angka_id(m_w_sn["MAE"], decimals=2),
            "RMSE (cup)": format_angka_id(m_w_sn["RMSE"], decimals=2),
            "MAPE (%)": format_angka_id(m_w_sn["MAPE"], decimals=2),
            "Tanggal RF lebih dekat": "–",
        })

    tabel_4_13 = pd.DataFrame(rows_4_13)
    save_table_outputs(
        tabel_4_13,
        stem="Tabel_4_13_evaluasi_per_jendela",
        title="Tabel 4.13 Hasil evaluasi Random Forest Regression pada setiap jendela",
    )

    tabel_4_16 = pd.DataFrame(rows_4_16)
    save_table_outputs(
        tabel_4_16,
        stem="Tabel_4_16_perbandingan_per_jendela",
        title="Tabel 4.16 Perbandingan hasil evaluasi pada setiap jendela",
    )

    # Tabel 4.14
    tabel_4_14 = pd.DataFrame([
        {
            "Model": "Random Forest Regression",
            "MAE (cup)": format_angka_id(m_test_rf["MAE"], decimals=2),
            "RMSE (cup)": format_angka_id(m_test_rf["RMSE"], decimals=2),
            "MAPE (%)": format_angka_id(m_test_rf["MAPE"], decimals=2),
            "n": str(m_test_rf["n"]),
            "n MAPE": str(m_test_rf["n_MAPE"]),
        },
        {
            "Model": "Seasonal naive (periode 7)",
            "MAE (cup)": format_angka_id(m_test_sn["MAE"], decimals=2),
            "RMSE (cup)": format_angka_id(m_test_sn["RMSE"], decimals=2),
            "MAPE (%)": format_angka_id(m_test_sn["MAPE"], decimals=2),
            "n": str(m_test_sn["n"]),
            "n MAPE": str(m_test_sn["n_MAPE"]),
        },
    ])
    save_table_outputs(
        tabel_4_14,
        stem="Tabel_4_14_perbandingan_metrik_uji",
        title="Tabel 4.14 Perbandingan metrik evaluasi pada data uji",
    )

    # Tabel 4.15
    diff_mae = m_test_sn["MAE"] - m_test_rf["MAE"]
    diff_rmse = m_test_sn["RMSE"] - m_test_rf["RMSE"]
    diff_mape = m_test_sn["MAPE"] - m_test_rf["MAPE"]
    rel_mae = 100.0 * diff_mae / m_test_sn["MAE"]
    rel_rmse = 100.0 * diff_rmse / m_test_sn["RMSE"]

    tabel_4_15 = pd.DataFrame([
        {
            "Metrik": "MAE (cup)",
            "Random Forest Regression": format_angka_id(m_test_rf["MAE"], decimals=2),
            "Seasonal naive": format_angka_id(m_test_sn["MAE"], decimals=2),
            "Selisih": f"{format_angka_id(diff_mae, decimals=2)} cup",
            "Selisih relatif": f"{format_angka_id(rel_mae, decimals=1)}% lebih rendah",
        },
        {
            "Metrik": "RMSE (cup)",
            "Random Forest Regression": format_angka_id(m_test_rf["RMSE"], decimals=2),
            "Seasonal naive": format_angka_id(m_test_sn["RMSE"], decimals=2),
            "Selisih": f"{format_angka_id(diff_rmse, decimals=2)} cup",
            "Selisih relatif": f"{format_angka_id(rel_rmse, decimals=1)}% lebih rendah",
        },
        {
            "Metrik": "MAPE (%)",
            "Random Forest Regression": format_angka_id(m_test_rf["MAPE"], decimals=2),
            "Seasonal naive": format_angka_id(m_test_sn["MAPE"], decimals=2),
            "Selisih": f"{format_angka_id(diff_mape, decimals=2)} poin persentase",
            "Selisih relatif": "–",
        },
    ])
    save_table_outputs(
        tabel_4_15,
        stem="Tabel_4_15_selisih_metrik_baseline",
        title="Tabel 4.15 Perbedaan metrik Random Forest Regression dan seasonal naive",
    )

    # Tabel 4.17 (Rata-rata historis)
    tabel_4_17 = pd.DataFrame([
        {
            "Metode": "Rata-rata historis",
            "MAE (cup)": format_angka_id(m_test_hist["MAE"], decimals=2),
            "RMSE (cup)": format_angka_id(m_test_hist["RMSE"], decimals=2),
            "MAPE (%)": format_angka_id(m_test_hist["MAPE"], decimals=2),
        },
        {
            "Metode": "Random Forest Regression",
            "MAE (cup)": format_angka_id(m_test_rf["MAE"], decimals=2),
            "RMSE (cup)": format_angka_id(m_test_rf["RMSE"], decimals=2),
            "MAPE (%)": format_angka_id(m_test_rf["MAPE"], decimals=2),
        },
        {
            "Metode": "Seasonal naive (periode 7)",
            "MAE (cup)": format_angka_id(m_test_sn["MAE"], decimals=2),
            "RMSE (cup)": format_angka_id(m_test_sn["RMSE"], decimals=2),
            "MAPE (%)": format_angka_id(m_test_sn["MAPE"], decimals=2),
        },
    ])
    save_table_outputs(
        tabel_4_17,
        stem="Tabel_4_17_rata_rata_historis",
        title="Tabel 4.17 Pemeriksaan tambahan dengan prediksi rata-rata historis",
    )

    # Tabel 4.18 (Uji kepekaan: 1-step historis & imputasi diganti 53 cup)
    cal_53 = cal.copy()
    cal_53.loc[pd.Timestamp("2026-11-19"), "sales_feature"] = 53.0
    feat_53 = build_feature_df(cal_53)
    pred_all_53 = eval_test_windows(cal_53, feat_53, test_start, test_end, best_params, seed)
    ev_53 = pred_all_53[pred_all_53["operasional"]].copy()
    m_test_53 = compute_metrics(ev_53["aktual"], ev_53["rf_prediksi"])

    mae_j3_main = float(np.mean(np.abs(ev.loc[ev["jendela"] == 3, "aktual"] - ev.loc[ev["jendela"] == 3, "rf_prediksi"])))
    mae_j3_1step = float(np.mean(np.abs(ev.loc[ev["jendela"] == 3, "aktual"] - ev.loc[ev["jendela"] == 3, "rf_1step_prediksi"])))
    mae_j3_53 = float(np.mean(np.abs(ev_53.loc[ev_53["jendela"] == 3, "aktual"] - ev_53.loc[ev_53["jendela"] == 3, "rf_prediksi"])))

    tabel_4_18 = pd.DataFrame([
        {
            "Skenario": "Hasil utama (rekursif, imputasi 71 cup)",
            "MAE seluruh data uji (cup)": format_angka_id(m_test_rf["MAE"], decimals=2),
            "MAE jendela 3 (cup)": format_angka_id(mae_j3_main, decimals=2),
        },
        {
            "Skenario": "Prediksi satu hari dengan lag dari kalender historis",
            "MAE seluruh data uji (cup)": format_angka_id(m_test_1step["MAE"], decimals=2),
            "MAE jendela 3 (cup)": format_angka_id(mae_j3_1step, decimals=2),
        },
        {
            "Skenario": "Rekursif, imputasi diganti 53 cup",
            "MAE seluruh data uji (cup)": format_angka_id(m_test_53["MAE"], decimals=2),
            "MAE jendela 3 (cup)": format_angka_id(mae_j3_53, decimals=2),
        },
    ])
    save_table_outputs(
        tabel_4_18,
        stem="Tabel_4_18_uji_kepekaan_uji",
        title="Tabel 4.18 Pemeriksaan tambahan terhadap peramalan rekursif dan nilai imputasi",
    )

    # Grafik 4.8, 4.9, 4.10
    plot_test_series(pred_all, "Gambar_4_8_aktual_vs_rf_uji.png", include_sn=False)
    buat_gambar_4_9(m_test_rf, m_test_sn)
    plot_test_series(pred_all, "Gambar_4_10_aktual_rf_seasonal_naive.png", include_sn=True)

    # Simpan rincian evaluasi untuk digunakan pada 06_peramalan_7hari.py (Tabel 4.22)
    eval_out = DATA_DIR / "evaluasi_prediksi_uji.csv"
    pred_all.to_csv(eval_out, index=False, encoding="utf-8-sig")

    print("\n=== TABEL 4.11 ===")
    print(tabel_4_11.to_string(index=False))
    print("\n=== TABEL 4.12 ===")
    print(tabel_4_12.to_string(index=False))
    print("\n=== TABEL 4.13 ===")
    print(tabel_4_13.to_string(index=False))
    print("\n=== TABEL 4.14 ===")
    print(tabel_4_14.to_string(index=False))
    print("\n=== TABEL 4.15 ===")
    print(tabel_4_15.to_string(index=False))
    print("\n=== TABEL 4.16 ===")
    print(tabel_4_16.to_string(index=False))
    print("\n=== TABEL 4.17 ===")
    print(tabel_4_17.to_string(index=False))
    print("\n=== TABEL 4.18 ===")
    print(tabel_4_18.to_string(index=False))
    print(f"\nTersimpan rincian evaluasi uji: {eval_out}")


if __name__ == "__main__":
    main()
