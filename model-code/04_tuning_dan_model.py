"""
04_tuning_dan_model.py
Subbab 4.4: Hasil Pembentukan Model Random Forest Regression

Membaca data kalender dan data fitur hasil pra-pemrosesan (output/data/),
melakukan:
- Subbab 4.4.1: Verifikasi 11 fitur (4 lag + 7 one-hot hari) pada 99 baris
  (98 target valid) -> Tabel 4.6
- Subbab 4.4.2: Pembagian data kronologis 80:20 (78 latih, 21/20 valid uji)
  -> Tabel 4.7
- Subbab 4.4.3: Grid Search 48 kombinasi dengan 3-fold expanding window dan
  peramalan rekursif 7 hari (random_state=42) -> Tabel 4.8, Tabel 4.9, Tabel 4.10
- Menyimpan parameter terbaik (best_params.json), info split (split_info.json),
  dan seluruh hasil grid search (hasil_grid_search.csv).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid

from utils_proyek import (
    DATA_DIR,
    HARI_ID,
    HARI_LIBUR_HISTORIS,
    LAGS,
    ensure_output_dirs,
    format_angka_id,
    format_tanggal_id,
    save_table_outputs,
)

DOW_COLS = [f"hari_{h}" for h in HARI_ID]
FEATURE_COLS = [f"lag_{k}" for k in LAGS] + DOW_COLS
SEED = 42
HORIZON = 7
TRAIN_RATIO = 0.8
N_FOLDS = 3

PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [3, 5, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", 1.0],
}


def feature_vector_from_hist(date: pd.Timestamp, hist: dict[pd.Timestamp, float]) -> dict[str, float]:
    """Membentuk vektor 11 fitur untuk tanggal `date` hanya dari riwayat < date."""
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
    """Meramalkan `dates` secara rekursif hanya memakai informasi sebelum `origin`."""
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


def buat_tabel_4_6(feat: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Menyusun Tabel 4.6 Contoh baris dataset hasil pembentukan fitur."""
    contoh_tanggal = [
        pd.Timestamp("2026-08-18"),
        pd.Timestamp("2026-08-19"),
        pd.Timestamp("2026-08-20"),
        pd.Timestamp("2026-11-19"),
        pd.Timestamp("2026-11-20"),
    ]
    imputed_dates = {d for d in cal.index[cal["is_imputed"]]}
    rows = []
    for d in contoh_tanggal:
        r = feat.loc[d]
        y_t = str(int(round(float(r["target"])))) if bool(r["target_valid"]) else "tidak valid"
        lag1_date = d - pd.Timedelta(days=1)
        lag1_val = int(round(float(r["lag_1"])))
        lag1_str = f"{lag1_val} (imp.)" if lag1_date in imputed_dates else str(lag1_val)
        rows.append({
            "Tanggal": format_tanggal_id(d),
            "Y(t)": y_t,
            "Y(t - 1)": lag1_str,
            "Y(t - 2)": str(int(round(float(r["lag_2"])))),
            "Y(t - 3)": str(int(round(float(r["lag_3"])))),
            "Y(t - 7)": str(int(round(float(r["lag_7"])))),
            "Hari": HARI_ID[d.weekday()],
        })
    return pd.DataFrame(rows)


def buat_tabel_4_7(feat: pd.DataFrame, train_end: pd.Timestamp, test_start: pd.Timestamp) -> pd.DataFrame:
    """Menyusun Tabel 4.7 Pembagian data latih dan data uji."""
    train_feat = feat[feat.index <= train_end]
    test_feat = feat[feat.index >= test_start]
    return pd.DataFrame([
        {
            "Bagian data": "Data latih",
            "Proporsi": "80%",
            "Rentang tanggal": "18 Agustus–3 November 2026",
            "Banyak baris": f"{len(train_feat)} (seluruhnya bertarget valid)",
        },
        {
            "Bagian data": "Data uji",
            "Proporsi": "20%",
            "Rentang tanggal": "4–24 November 2026",
            "Banyak baris": f"{len(test_feat)} ({int(test_feat['target_valid'].sum())} bertarget valid)",
        },
        {
            "Bagian data": "Keseluruhan",
            "Proporsi": "100%",
            "Rentang tanggal": "18 Agustus–24 November 2026",
            "Banyak baris": f"{len(feat)} ({int(feat['target_valid'].sum())} bertarget valid)",
        },
    ])


def buat_tabel_4_8() -> pd.DataFrame:
    """Menyusun Tabel 4.8 Ruang pencarian parameter pada grid search."""
    return pd.DataFrame([
        ("n_estimators", "100; 200"),
        ("max_depth", "3; 5; tanpa batas"),
        ("min_samples_split", "2; 5"),
        ("min_samples_leaf", "1; 2"),
        ("max_features", "akar jumlah fitur (sqrt); 1,0"),
    ], columns=["Parameter", "Nilai yang diuji"])


def buat_tabel_4_9(best: dict[str, object]) -> pd.DataFrame:
    """Menyusun Tabel 4.9 Kombinasi parameter terbaik Random Forest Regression."""
    ket = {
        "n_estimators": "Banyak pohon keputusan dalam model",
        "max_depth": "Kedalaman maksimum setiap pohon",
        "min_samples_split": "Banyak sampel minimum pada simpul agar dapat dipisahkan",
        "min_samples_leaf": "Banyak sampel minimum pada setiap daun",
        "max_features": "Proporsi fitur yang dipertimbangkan pada setiap pemisahan",
    }
    rows = []
    for param in ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features"]:
        val = best[param]
        if param == "max_depth" and val is None:
            val_str = "Tanpa batas"
        elif param == "max_features" and isinstance(val, float):
            val_str = format_angka_id(val, decimals=1)
        else:
            val_str = str(val)
        rows.append({
            "Parameter": param,
            "Nilai terbaik": val_str,
            "Keterangan": ket[param],
        })
    return pd.DataFrame(rows)


def buat_tabel_4_10(grid_df: pd.DataFrame) -> pd.DataFrame:
    """Menyusun Tabel 4.10 Lima kombinasi parameter dengan MAE validasi rata-rata terendah."""
    top5 = grid_df.head(5).copy()
    rows = []
    for idx, r in enumerate(top5.itertuples(index=False), start=1):
        md = "Tanpa batas" if pd.isna(r.max_depth) else str(int(r.max_depth))
        rows.append({
            "No.": str(idx),
            "max_depth": md,
            "min_samples_split": str(int(r.min_samples_split)),
            "n_estimators": str(int(r.n_estimators)),
            "MAE lipatan 1": format_angka_id(float(r.MAE_fold1), decimals=2),
            "MAE lipatan 2": format_angka_id(float(r.MAE_fold2), decimals=2),
            "MAE lipatan 3": format_angka_id(float(r.MAE_fold3), decimals=2),
            "MAE rata-rata": format_angka_id(float(r.MAE_rata2), decimals=2),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ensure_output_dirs()

    cal = pd.read_csv(DATA_DIR / "data_kalender.csv", parse_dates=["tanggal"]).set_index("tanggal")
    cal["is_operating"] = cal["is_operating"].astype(bool)
    cal["is_imputed"] = cal["is_imputed"].astype(bool)

    feat = pd.read_csv(DATA_DIR / "data_fitur.csv", parse_dates=["tanggal"]).set_index("tanggal")
    feat["target_valid"] = feat["target_valid"].astype(bool)

    assert len(FEATURE_COLS) == 11
    assert len(feat) == 99
    assert int(feat["target_valid"].sum()) == 98

    # Tabel 4.6
    tabel_4_6 = buat_tabel_4_6(feat, cal)
    csv_4_6, xlsx_4_6 = save_table_outputs(
        tabel_4_6,
        stem="Tabel_4_6_contoh_baris_fitur",
        title="Tabel 4.6 Contoh baris dataset hasil pembentukan fitur",
        col_widths={
            "Tanggal": 18, "Y(t)": 13, "Y(t - 1)": 13, "Y(t - 2)": 11,
            "Y(t - 3)": 11, "Y(t - 7)": 11, "Hari": 12,
        },
    )
    print("\n=== TABEL 4.6 ===")
    print(tabel_4_6.to_string(index=False))

    # Pembagian data kronologis 80:20 (Tabel 4.7)
    valid_dates = feat.index[feat["target_valid"]]
    n_train = int(np.floor(TRAIN_RATIO * len(valid_dates)))
    train_end = valid_dates[n_train - 1]
    test_start = train_end + pd.Timedelta(days=1)
    test_end = cal.index.max()

    tabel_4_7 = buat_tabel_4_7(feat, train_end, test_start)
    csv_4_7, xlsx_4_7 = save_table_outputs(
        tabel_4_7,
        stem="Tabel_4_7_pembagian_data",
        title="Tabel 4.7 Pembagian data latih dan data uji",
        col_widths={
            "Bagian data": 16,
            "Proporsi": 12,
            "Rentang tanggal": 28,
            "Banyak baris": 30,
        },
    )
    print("\n=== TABEL 4.7 ===")
    print(tabel_4_7.to_string(index=False))

    # Tabel 4.8
    tabel_4_8 = buat_tabel_4_8()
    csv_4_8, xlsx_4_8 = save_table_outputs(
        tabel_4_8,
        stem="Tabel_4_8_ruang_pencarian_grid",
        title="Tabel 4.8 Ruang pencarian parameter pada grid search",
        col_widths={"Parameter": 24, "Nilai yang diuji": 32},
    )

    # Expanding window 3 folds pada data latih
    folds = [
        (
            train_end - pd.Timedelta(days=HORIZON * k - 1),
            train_end - pd.Timedelta(days=HORIZON * (k - 1)),
        )
        for k in range(N_FOLDS, 0, -1)
    ]
    print("\n=== LIPATAN VALIDASI (EXPANDING WINDOW) ===")
    for i, (o, e) in enumerate(folds, 1):
        n_tr = int(((feat.index < o) & feat["target_valid"]).sum())
        n_va = int(feat.loc[o:e, "target_valid"].sum())
        print(f"Lipatan {i}: {o.date()} s.d. {e.date()} | latih={n_tr} | validasi={n_va}")

    hist_all = cal["sales_feature"].to_dict()
    closed_hist = set(HARI_LIBUR_HISTORIS.keys())

    def fold_mae(params: dict[str, object], origin: pd.Timestamp, end: pd.Timestamp) -> float:
        tr = feat[(feat.index < origin) & feat["target_valid"]]
        model = RandomForestRegressor(**params, random_state=SEED, n_jobs=1)
        model.fit(tr[FEATURE_COLS], tr["target"])
        pred_df = recursive_forecast(
            model=model,
            origin=origin,
            dates=pd.date_range(origin, end, freq="D"),
            hist_all=hist_all,
            closed_hist=closed_hist,
        )
        m = feat.loc[origin:end, "target_valid"]
        act = feat.loc[m[m].index, "target"]
        return float(np.mean(np.abs(act.values - pred_df.loc[act.index, "prediksi"].values)))

    grid = list(ParameterGrid(PARAM_GRID))
    print(f"\nMenjalankan Grid Search ({len(grid)} kombinasi x {N_FOLDS} lipatan)...")
    res = []
    for p in grid:
        maes = [fold_mae(p, o, e) for o, e in folds]
        res.append({
            **p,
            "MAE_fold1": maes[0],
            "MAE_fold2": maes[1],
            "MAE_fold3": maes[2],
            "MAE_rata2": float(np.mean(maes)),
        })

    grid_df = pd.DataFrame(res).sort_values("MAE_rata2", kind="mergesort").reset_index(drop=True)
    grid_out = DATA_DIR / "hasil_grid_search.csv"
    grid_df.to_csv(grid_out, index=False, encoding="utf-8-sig")

    best: dict[str, object] = {}
    for k in PARAM_GRID:
        v = grid_df.loc[0, k]
        if pd.isna(v):
            best[k] = None
        elif k in ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf"):
            best[k] = int(v)
        elif k == "max_features":
            best[k] = float(v) if str(v) != "sqrt" else "sqrt"
        else:
            best[k] = v

    # Tabel 4.9 & Tabel 4.10
    tabel_4_9 = buat_tabel_4_9(best)
    csv_4_9, xlsx_4_9 = save_table_outputs(
        tabel_4_9,
        stem="Tabel_4_9_parameter_terbaik",
        title="Tabel 4.9 Kombinasi parameter terbaik Random Forest Regression",
        col_widths={"Parameter": 22, "Nilai terbaik": 16, "Keterangan": 52},
    )

    tabel_4_10 = buat_tabel_4_10(grid_df)
    csv_4_10, xlsx_4_10 = save_table_outputs(
        tabel_4_10,
        stem="Tabel_4_10_lima_kombinasi_terbaik",
        title="Tabel 4.10 Lima kombinasi parameter dengan MAE validasi rata-rata terendah",
        col_widths={
            "No.": 6, "max_depth": 14, "min_samples_split": 18, "n_estimators": 14,
            "MAE lipatan 1": 15, "MAE lipatan 2": 15, "MAE lipatan 3": 15, "MAE rata-rata": 15,
        },
    )

    best_info = {
        "best_params": best,
        "random_state": SEED,
        "mae_validasi_rata2": float(grid_df.loc[0, "MAE_rata2"]),
        "mae_validasi_max": float(grid_df["MAE_rata2"].max()),
        "train_start": str(feat.index.min().date()),
        "train_end": str(train_end.date()),
        "test_start": str(test_start.date()),
        "test_end": str(test_end.date()),
        "n_train": int((feat.index <= train_end).sum()),
        "n_test_rows": int((feat.index >= test_start).sum()),
        "n_test_valid": int(feat.loc[feat.index >= test_start, "target_valid"].sum()),
    }
    best_json = DATA_DIR / "best_params.json"
    best_json.write_text(json.dumps(best_info, indent=2), encoding="utf-8")

    print("\n=== TABEL 4.9 (PARAMETER TERBAIK) ===")
    print(tabel_4_9.to_string(index=False))
    print(
        f"\nRentang MAE rata-rata 48 kombinasi: {grid_df['MAE_rata2'].min():.2f} s.d. "
        f"{grid_df['MAE_rata2'].max():.2f} cup (laporan: 14,08 s.d. 17,05)"
    )
    print("\n=== TABEL 4.10 (TOP 5 KOMBINASI) ===")
    print(tabel_4_10.to_string(index=False))

    for p in (csv_4_6, xlsx_4_6, csv_4_7, xlsx_4_7, csv_4_8, xlsx_4_8, csv_4_9, xlsx_4_9, csv_4_10, xlsx_4_10, grid_out, best_json):
        print(f"Tersimpan: {p}")


if __name__ == "__main__":
    main()
