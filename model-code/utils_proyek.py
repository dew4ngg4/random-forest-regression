"""
Konfigurasi dan fungsi utilitas bersama untuk proyek peramalan penjualan
es jeruk peras menggunakan Random Forest Regression (Recursive Forecasting).
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from matplotlib import font_manager

# ==============================================================================
# KONFIGURASI UTAMA PROYEK
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
MAIN_DATASET_PATH = BASE_DIR / "dataset_penjualan_es_jeruk_peras.xlsx"
ADDITIONAL_DATASET_PATH = BASE_DIR / "dataset tambahan.xlsx"

OUT_DIR = BASE_DIR / "output"
GRAFIK_DIR = OUT_DIR / "grafik"
TABEL_DIR = OUT_DIR / "tabel"
DATA_DIR = OUT_DIR / "data"

TAHUN_DATA = 2026
TANGGAL_AWAL = pd.Timestamp("2026-08-11")
TANGGAL_AKHIR = pd.Timestamp("2026-11-24")

# Hari libur historis -> tanggal sumber imputasi (Kamis 19 Nov <- Kamis 12 Nov)
HARI_LIBUR_HISTORIS = {
    pd.Timestamp("2026-11-19"): pd.Timestamp("2026-11-12"),
}

LAGS = [1, 2, 3, 7]
HARI_ID = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
BULAN_SINGKAT = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
BULAN_PANJANG = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]

MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "mei": 5, "jun": 6,
    "jul": 7, "agu": 8, "sep": 9, "okt": 10, "nov": 11, "nop": 11, "des": 12,
}

# Palet warna seragam sesuai grafik pada laporan PDF
WARNA_BIRU = "#1F4E79"
WARNA_MERAH = "#C0392B"
WARNA_ABU = "#7F8C8D"
WARNA_GRID = "#E5E7E9"
DPI_EKSPOR = 300


def ensure_output_dirs() -> None:
    """Memastikan direktori keluaran tersedia."""
    for d in (OUT_DIR, GRAFIK_DIR, TABEL_DIR, DATA_DIR):
        d.mkdir(parents=True, exist_ok=True)


def setup_plot_style() -> str:
    """Mengatur gaya matplotlib agar seragam dengan laporan (Times New Roman, 300 DPI)."""
    tersedia = {f.name for f in font_manager.fontManager.ttflist}
    font_terpilih = "DejaVu Serif"
    for kandidat in ("Times New Roman", "Liberation Serif", "DejaVu Serif"):
        if kandidat in tersedia:
            font_terpilih = kandidat
            break

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [font_terpilih],
        "font.size": 10.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "mathtext.fontset": "stix",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": DPI_EKSPOR,
        "savefig.facecolor": "white",
    })
    return font_terpilih


def parse_tanggal_id(value: object, year: int = TAHUN_DATA) -> pd.Timestamp:
    """Mengonversi string tanggal Indonesia (mis. '11 agust', '19 nop') menjadi Timestamp."""
    if isinstance(value, (dt.datetime, dt.date, pd.Timestamp)):
        return pd.Timestamp(value).normalize()
    if value is None:
        return pd.NaT
    m = re.match(r"^\s*(\d{1,2})\s+([A-Za-z]+)", str(value))
    if not m:
        return pd.NaT
    kode_bulan = m.group(2)[:3].lower()
    if kode_bulan not in MONTH_MAP:
        return pd.NaT
    try:
        return pd.Timestamp(year, MONTH_MAP[kode_bulan], int(m.group(1)))
    except ValueError:
        return pd.NaT


def format_tanggal_id(ts: pd.Timestamp, singkat: bool = False) -> str:
    """Memformat Timestamp menjadi tanggal berbahasa Indonesia."""
    bulan = BULAN_SINGKAT if singkat else BULAN_PANJANG
    return f"{ts.day} {bulan[ts.month - 1]} {ts.year}"


def format_angka_id(val: float, decimals: int = 2, thousands: bool = True) -> str:
    """Memformat angka ke format Indonesia (pemisah ribuan titik, desimal koma)."""
    if pd.isna(val):
        return "-"
    if decimals == 0:
        s = f"{int(round(val)):,}"
    else:
        s = f"{val:,.{decimals}f}"
    if thousands:
        s = s.replace(",", "_").replace(".", ",").replace("_", ".")
    else:
        s = s.replace(",", "").replace(".", ",")
    return s


def load_main_dataset_raw(
    path: Path = MAIN_DATASET_PATH,
    start_date: pd.Timestamp = TANGGAL_AWAL,
    end_date: pd.Timestamp = TANGGAL_AKHIR,
) -> pd.DataFrame:
    """
    Membaca dataset utama (dataset_penjualan_es_jeruk_peras.xlsx).
    Hanya mengambil kolom 'Tanggal' dan 'jumlah cup', mengabaikan kolom
    'Pengeluaran' dan 'Pemasukan', serta membatasi periode pada
    11 Agustus - 24 November 2026.
    """
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb.active

    hdr_row = None
    block_starts: list[int] = []
    for r in range(1, min(10, ws.max_row + 1)):
        starts = [
            c for c in range(1, ws.max_column + 1)
            if str(ws.cell(r, c).value or "").strip().lower() == "tanggal"
        ]
        if starts:
            hdr_row = r
            block_starts = starts
            break

    if hdr_row is None:
        raise ValueError("Header 'Tanggal' tidak ditemukan pada dataset utama.")

    rows = []
    for idx_blok, c_tgl in enumerate(block_starts):
        c_end = block_starts[idx_blok + 1] if idx_blok + 1 < len(block_starts) else ws.max_column + 1
        c_cup = None
        for c in range(c_tgl + 1, c_end):
            hdr_name = str(ws.cell(hdr_row, c).value or "").strip().lower()
            if hdr_name == "jumlah cup":
                c_cup = c
                break
        if c_cup is None:
            raise ValueError(f"Kolom 'jumlah cup' tidak ditemukan pada blok kolom {c_tgl}.")

        for r in range(hdr_row + 1, ws.max_row + 1):
            raw_tgl = ws.cell(r, c_tgl).value
            if raw_tgl is None:
                continue
            tgl_str = str(raw_tgl).strip()
            if not tgl_str or tgl_str.lower().startswith("jumlah"):
                continue
            parsed_tgl = parse_tanggal_id(raw_tgl, TAHUN_DATA)
            raw_cup = ws.cell(r, c_cup).value
            rows.append({
                "tanggal_teks": tgl_str,
                "tanggal": parsed_tgl,
                "jumlah_cup_raw": raw_cup,
            })

    df = pd.DataFrame(rows)
    # Filter ketat hanya pada periode penelitian utama (11 Agustus - 24 November 2026)
    mask_periode = df["tanggal"].isna() | (
        (df["tanggal"] >= start_date) & (df["tanggal"] <= end_date)
    )
    df = df.loc[mask_periode].copy()
    df = df.sort_values("tanggal", kind="stable").reset_index(drop=True)
    return df


def save_table_outputs(
    df: pd.DataFrame,
    stem: str,
    title: str | None = None,
    right_align_cols: Iterable[str] = (),
    left_align_cols: Iterable[str] = (),
    col_widths: dict[str, float] | None = None,
) -> tuple[Path, Path]:
    """Menyimpan DataFrame tabel ke format CSV dan XLSX dengan gaya laporan."""
    ensure_output_dirs()
    csv_path = TABEL_DIR / f"{stem}.csv"
    xlsx_path = TABEL_DIR / f"{stem}.xlsx"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data"

    start_row = 1
    if title:
        ws.cell(1, 1, title)
        ws.cell(1, 1).font = Font(name="Times New Roman", size=11, bold=True)
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(df.columns))
        ws.cell(1, 1).alignment = Alignment(horizontal="center", vertical="center")
        start_row = 3

    thin = Side(border_style="thin", color="000000")
    border_all = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_fill = PatternFill(start_color="D9D9D9", end_color="D9D9D9", fill_type="solid")
    header_font = Font(name="Times New Roman", size=10.5, bold=True)
    body_font = Font(name="Times New Roman", size=10.5)

    for j, col_name in enumerate(df.columns, start=1):
        cell = ws.cell(start_row, j, col_name)
        cell.font = header_font
        cell.fill = header_fill
        cell.border = border_all
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    right_set = set(right_align_cols)
    left_set = set(left_align_cols)

    for i, row in enumerate(df.itertuples(index=False), start=start_row + 1):
        for j, val in enumerate(row, start=1):
            col_name = df.columns[j - 1]
            cell = ws.cell(i, j, val)
            cell.font = body_font
            cell.border = border_all
            if col_name in left_set:
                horiz = "left"
            elif col_name in right_set:
                horiz = "right"
            else:
                horiz = "center"
            cell.alignment = Alignment(horizontal=horiz, vertical="center", wrap_text=True)

    col_widths = col_widths or {}
    for j, col_name in enumerate(df.columns, start=1):
        col_letter = get_column_letter(j)
        if col_name in col_widths:
            ws.column_dimensions[col_letter].width = col_widths[col_name]
        else:
            max_len = max(
                [len(str(col_name))] + [len(str(v)) for v in df[col_name].tolist()]
            )
            ws.column_dimensions[col_letter].width = min(max(max_len + 4, 12), 45)

    wb.save(xlsx_path)
    return csv_path, xlsx_path
