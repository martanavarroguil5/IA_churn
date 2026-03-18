"""Aplicacion Streamlit para explorar resultados y entregables del pipeline."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter, PercentFormatter


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.project_paths import (  # noqa: E402
    DOCS_BUSINESS_DIR,
    DOCS_PRESENTATION_DIR,
    DOCS_REFERENCE_DIR,
    EDA_ARTIFACTS_DIR,
    EDA_TABLES_DIR,
    FEATURE_ENGINEERING_ARTIFACTS_DIR,
    FEATURE_ENGINEERING_TABLES_DIR,
    EVALUATION_ARTIFACTS_DIR,
    EVALUATION_TABLES_DIR,
    PREDICTION_ARTIFACTS_DIR,
    PREDICTION_TABLES_DIR,
    PREDICTION_VALIDATION_DIR,
    PREDICTION_VALIDATION_TABLES_DIR,
    PREPROCESSING_ARTIFACTS_DIR,
    PREPROCESSING_TABLES_DIR,
    STRATEGY_ARTIFACTS_DIR,
    STRATEGY_TABLES_DIR,
    TRAINING_ARTIFACTS_DIR,
    TRAINING_CV_CURVES_DIR,
    TRAINING_EXPLAINABILITY_DIR,
)

EDA_DIR = EDA_ARTIFACTS_DIR
EDA_TABLE_DIR = EDA_TABLES_DIR
PREPROCESSING_DIR = PREPROCESSING_ARTIFACTS_DIR
PREPROCESSING_TABLE_DIR = PREPROCESSING_TABLES_DIR
FEATURE_DIR = FEATURE_ENGINEERING_ARTIFACTS_DIR
FEATURE_TABLE_DIR = FEATURE_ENGINEERING_TABLES_DIR
TRAINING_DIR = TRAINING_ARTIFACTS_DIR
TRAINING_EXPLAIN_DIR = TRAINING_EXPLAINABILITY_DIR
TRAINING_CV_DIR = TRAINING_CV_CURVES_DIR
EVALUATION_DIR = EVALUATION_ARTIFACTS_DIR
PREDICTION_DIR = PREDICTION_ARTIFACTS_DIR
PREDICTION_VALIDATION_ARTIFACTS_DIR = PREDICTION_VALIDATION_DIR
STRATEGY_DIR = STRATEGY_ARTIFACTS_DIR
EVALUATION_TABLE_DIR = EVALUATION_TABLES_DIR
PREDICTION_TABLE_DIR = PREDICTION_TABLES_DIR
PREDICTION_VALIDATION_TABLE_DIR = PREDICTION_VALIDATION_TABLES_DIR
STRATEGY_TABLE_DIR = STRATEGY_TABLES_DIR


st.set_page_config(
    page_title="IA Churn 3 | Decision Console",
    page_icon="▣",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=Source+Serif+4:wght@500;600;700&display=swap');

        :root {
            --canvas: #efe7d7;
            --paper: #f8f2e8;
            --surface: rgba(255, 252, 247, 0.90);
            --surface-strong: rgba(255, 255, 255, 0.96);
            --ink: #17211d;
            --ink-soft: #5a6861;
            --slate: #21312b;
            --slate-soft: #2c3f38;
            --steel: #2f6b57;
            --steel-soft: #d7e4dc;
            --sand: #a97934;
            --line: rgba(23, 33, 29, 0.10);
            --line-strong: rgba(23, 33, 29, 0.18);
            --card: rgba(255, 252, 247, 0.82);
            --card-solid: rgba(255, 252, 247, 0.95);
            --shadow: 0 18px 42px rgba(46, 36, 24, 0.05);
            --shadow-soft: 0 10px 24px rgba(33, 25, 18, 0.04);
            --table-shell: rgba(248, 242, 232, 0.94);
            --table-cell: #f7f1e6;
            --table-cell-soft: #f3ebdd;
            --table-header: #ece1cf;
            --table-header-hover: #e4d6c1;
            --table-header-focus: #d9cab1;
            --table-border: rgba(23, 33, 29, 0.12);
            --table-text: #17211d;
            --table-text-soft: #5a6861;
            --table-text-faint: rgba(90, 104, 97, 0.58);
            --table-accent: #2f6b57;
            --table-accent-soft: rgba(47, 107, 87, 0.14);
            --table-search: rgba(169, 121, 52, 0.14);
        }

        @media (prefers-color-scheme: dark) {
            :root {
                --table-shell: rgba(20, 29, 26, 0.96);
                --table-cell: #16211e;
                --table-cell-soft: #1b2a26;
                --table-header: #22312c;
                --table-header-hover: #294038;
                --table-header-focus: #335046;
                --table-border: rgba(228, 235, 231, 0.10);
                --table-text: #edf2ee;
                --table-text-soft: rgba(237, 242, 238, 0.76);
                --table-text-faint: rgba(237, 242, 238, 0.46);
                --table-accent: #6eb89b;
                --table-accent-soft: rgba(110, 184, 155, 0.20);
                --table-search: rgba(169, 121, 52, 0.22);
            }
        }

        .stApp {
            background:
                radial-gradient(circle at top right, rgba(166, 119, 42, 0.10), transparent 28%),
                radial-gradient(circle at bottom left, rgba(47, 107, 87, 0.08), transparent 34%),
                linear-gradient(180deg, #f8f3e7 0%, #f3ecde 100%);
            color: var(--ink);
            font-family: 'IBM Plex Sans', sans-serif;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #22312c 0%, #1a2521 100%);
            border-right: 1px solid rgba(255,255,255,0.05);
        }

        section[data-testid="stSidebar"] * {
            color: #f5efe2 !important;
            font-family: 'IBM Plex Sans', sans-serif;
        }

        section[data-testid="stSidebar"] .block-container {
            padding: 1.1rem 1rem 1.5rem 1rem;
        }

        .block-container {
            padding-top: 1.35rem;
            padding-bottom: 3.4rem;
            max-width: 1480px;
        }

        [data-testid="stDecoration"] {
            display: none;
        }

        header[data-testid="stHeader"] {
            display: none;
        }

        [data-testid="stAppViewContainer"] > .main {
            padding-top: 0;
        }

        p, li {
            line-height: 1.62;
        }

        [data-testid="stVerticalBlock"] > [data-testid="element-container"] {
            margin-bottom: 0.45rem;
        }

        [data-testid="stVerticalBlock"] > [data-testid="element-container"]:has([data-testid="stImage"]),
        [data-testid="stVerticalBlock"] > [data-testid="element-container"]:has([data-testid="stDataFrame"]) {
            margin-top: 0.35rem;
            margin-bottom: 0.95rem;
        }

        h1, h2, h3 {
            font-family: 'Source Serif 4', serif !important;
            color: var(--ink);
            letter-spacing: 0;
        }

        h1 {
            font-size: 2.55rem !important;
            line-height: 1 !important;
            margin-bottom: 0.55rem !important;
            max-width: none;
            white-space: nowrap;
        }

        h2 {
            margin: 0 0 0.7rem 0 !important;
            line-height: 1.04 !important;
        }

        h3 {
            margin: 0 0 0.9rem 0 !important;
            line-height: 1.08 !important;
        }

        .hero-shell {
            background: linear-gradient(180deg, rgba(255,255,255,0.82), rgba(250,244,232,0.96));
            border: 1px solid var(--line);
            border-radius: 28px;
            padding: 1.6rem;
            box-shadow: var(--shadow);
            position: relative;
            overflow: hidden;
        }

        .hero-grid {
            display: grid;
            gap: 1.05rem;
        }

        .hero-eyebrow, .section-kicker {
            text-transform: uppercase;
            letter-spacing: 0.16em;
            font-size: 0.68rem;
            font-weight: 700;
            color: var(--steel);
            margin-bottom: 0.35rem;
        }

        .hero-note {
            font-size: 1rem;
            color: var(--ink-soft);
            max-width: 70rem;
            margin-top: 0.9rem;
            margin-bottom: 0.15rem;
        }

        .action-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.8rem;
            margin-top: 1.2rem;
        }

        .action-card {
            background: rgba(255, 255, 255, 0.68);
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 1rem;
            min-height: 124px;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.55);
            position: relative;
            overflow: hidden;
        }

        .action-card::before {
            content: "";
            position: absolute;
            inset: 0 0 auto 0;
            height: 3px;
            background: #2f6b57;
        }

        .action-card-primary {
            background: linear-gradient(180deg, rgba(234, 244, 239, 0.98) 0%, rgba(223, 237, 231, 0.98) 100%);
            color: var(--ink);
            border-color: rgba(47, 107, 87, 0.18);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.72);
        }

        .action-card-primary::before {
            background: #2f6b57;
        }

        .action-label {
            text-transform: uppercase;
            font-size: 0.67rem;
            letter-spacing: 0.16em;
            color: inherit;
            opacity: 0.7;
            margin-bottom: 0.35rem;
        }

        .action-value {
            font-size: 1.46rem;
            line-height: 1.06;
            font-weight: 700;
            color: inherit;
            margin-bottom: 0.35rem;
            overflow-wrap: anywhere;
        }

        .action-copy {
            font-size: 0.88rem;
            line-height: 1.42;
            font-weight: 500;
            color: inherit;
            opacity: 0.84;
        }

        .hero-aside {
            background: linear-gradient(180deg, rgba(35, 52, 47, 0.97), rgba(26, 38, 34, 0.97));
            color: #f3f5f3;
            border-radius: 22px;
            padding: 1.2rem 1.15rem 1.1rem 1.15rem;
            border: 1px solid rgba(255,255,255,0.08);
            margin-top: 0.15rem;
        }

        .hero-funnel {
            display: grid;
            grid-template-columns: minmax(280px, 0.9fr) minmax(0, 1.7fr);
            gap: 1rem;
            align-items: center;
        }

        .aside-title {
            font-family: 'Source Serif 4', serif;
            font-size: 1.45rem;
            line-height: 1;
            margin: 0;
        }

        .aside-copy {
            font-size: 0.9rem;
            line-height: 1.5;
            color: rgba(246, 239, 226, 0.82);
        }

        .funnel-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.65rem;
            align-self: center;
        }

        .funnel-step {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.07);
            border-radius: 14px;
            padding: 0.72rem 0.82rem;
        }

        .funnel-label {
            text-transform: uppercase;
            letter-spacing: 0.16em;
            font-size: 0.66rem;
            color: rgba(246,239,226,0.64);
            margin-bottom: 0.24rem;
        }

        .funnel-value {
            font-size: 1.22rem;
            font-weight: 700;
            margin-bottom: 0.18rem;
        }

        .funnel-copy {
            font-size: 0.86rem;
            color: rgba(246, 239, 226, 0.76);
            line-height: 1.42;
        }

        .focus-list {
            margin: 0.8rem 0 0 0;
            padding-left: 1rem;
        }

        .focus-list li {
            margin-bottom: 0.42rem;
        }

        .section-card {
            background: var(--card);
            border: 1px solid var(--line);
            border-radius: 20px;
            padding: 1.4rem 1.45rem 1.5rem 1.45rem;
            box-shadow: var(--shadow-soft);
        }

        .simulation-control-card {
            box-shadow: none !important;
        }

        .section-lead {
            margin: 0.35rem 0 1.55rem 0;
        }

        .section-title {
            font-family: 'Source Serif 4', serif;
            font-size: 1.9rem;
            line-height: 1.02;
            color: var(--ink);
            margin-bottom: 0.55rem;
        }

        .section-copy {
            color: var(--ink-soft);
            max-width: 62rem;
            font-size: 0.96rem;
            line-height: 1.72;
            margin-bottom: 0.2rem;
        }

        .summary-grid {
            display: grid;
            grid-template-columns: minmax(0, 1.12fr) minmax(0, 1fr);
            gap: 0.95rem;
            margin-top: 1.35rem;
        }

        .story-card {
            background: linear-gradient(180deg, rgba(255,255,255,0.74), rgba(249,242,229,0.96));
            border: 1px solid var(--line);
            border-radius: 18px;
            padding: 1.15rem;
            min-height: 100%;
            display: flex;
            flex-direction: column;
            gap: 0.8rem;
            box-shadow: var(--shadow-soft);
        }

        .summary-grid > div:first-child {
            grid-row: span 2;
        }

        .story-card-dark {
            background: linear-gradient(180deg, #253731 0%, #1d2925 100%);
            color: #f4f6f4;
            border-color: rgba(255,255,255,0.08);
        }

        .story-card-featured {
            background: linear-gradient(180deg, rgba(255,255,255,0.86), rgba(248,241,228,0.98));
            gap: 1.15rem;
        }

        .story-card-accent {
            background: linear-gradient(180deg, rgba(234, 244, 239, 0.98) 0%, rgba(223, 237, 231, 0.98) 100%);
            color: var(--ink);
            border-color: rgba(47, 107, 87, 0.18);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.72), var(--shadow-soft);
            position: relative;
            overflow: hidden;
        }

        .story-card-accent::before {
            content: "";
            position: absolute;
            inset: 0 0 auto 0;
            height: 3px;
            background: #2f6b57;
        }

        .split-note {
            position: relative;
            padding: 0 1.15rem;
            margin: 0 0.2rem;
        }

        .split-note::before {
            content: "";
            position: absolute;
            top: 0.1rem;
            bottom: 0.1rem;
            left: 50%;
            width: 1px;
            background: linear-gradient(180deg, rgba(47,107,87,0.04), rgba(47,107,87,0.22), rgba(47,107,87,0.04));
        }

        .story-card-lead {
            display: flex;
            flex-direction: column;
            gap: 0.9rem;
        }

        .story-body {
            color: var(--ink-soft);
            max-width: 50rem;
            font-size: 1.12rem;
            line-height: 1.66;
        }

        .story-title {
            font-family: 'Source Serif 4', serif;
            font-size: 1.45rem;
            line-height: 1.05;
            margin-bottom: 0;
        }

        .story-value {
            font-size: 1.42rem;
            font-weight: 700;
            line-height: 1.05;
            margin-bottom: 0.5rem;
        }

        .story-list {
            margin: 0;
            padding-left: 1rem;
        }

        .story-list li {
            margin-bottom: 0.42rem;
        }

        .story-inline-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.8rem;
        }

        .story-inline-stat {
            background: rgba(255,255,255,0.62);
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 0.8rem 0.85rem;
            display: flex;
            flex-direction: column;
            gap: 0.45rem;
        }

        .story-card-featured .story-inline-grid {
            margin-top: 0.15rem;
        }

        .story-inline-stat-dark {
            background: linear-gradient(180deg, #253731 0%, #1d2925 100%);
            color: #f4f6f4;
            border-color: rgba(255,255,255,0.08);
            box-shadow: var(--shadow-soft);
        }

        .story-inline-stat-dark .story-inline-label {
            color: rgba(244, 246, 244, 0.72);
        }

        .story-inline-stat-dark .story-inline-copy {
            color: rgba(244, 246, 244, 0.82);
        }

        .story-inline-label {
            text-transform: uppercase;
            letter-spacing: 0.14em;
            font-size: 0.64rem;
            font-weight: 700;
            color: var(--steel);
            margin-bottom: 0.24rem;
        }

        .story-inline-value {
            font-size: 1.22rem;
            font-weight: 700;
            line-height: 1.05;
            margin-bottom: 0.24rem;
            overflow-wrap: anywhere;
        }

        .story-inline-copy {
            font-size: 0.88rem;
            line-height: 1.48;
            color: var(--ink-soft);
        }

        .insight-note {
            font-size: 1rem;
            line-height: 1.55;
            color: var(--ink-soft);
            margin-top: 0;
        }

        .stage-rail {
            background: var(--card-solid);
            border: 1px solid var(--line);
            border-radius: 22px;
            padding: 1.2rem;
            box-shadow: var(--shadow-soft);
        }

        .stage-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin-top: 0.9rem;
        }

        .stage-card {
            background: rgba(255,255,255,0.62);
            border: 1px solid var(--line);
            border-radius: 16px;
            padding: 0.92rem;
            min-height: 126px;
        }

        .stage-code {
            font-size: 0.64rem;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: var(--steel);
            font-weight: 700;
            margin-bottom: 0.26rem;
        }

        .stage-name {
            font-family: 'Source Serif 4', serif;
            font-size: 1.06rem;
            line-height: 1.05;
            margin-bottom: 0.35rem;
        }

        .stage-copy {
            font-size: 0.82rem;
            line-height: 1.36;
            color: var(--ink-soft);
        }

        .metric-card {
            border-radius: 18px;
            padding: 1.05rem 1.08rem 1.12rem 1.08rem;
            min-height: 0;
            height: auto;
            display: flex;
            flex-direction: column;
            justify-content: flex-start;
            box-sizing: border-box;
            margin-bottom: 1rem;
        }

        .metric-grid-4 {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.95rem;
            align-items: stretch;
        }

        .metric-card-dark {
            background: linear-gradient(180deg, #253731 0%, #1d2925 100%);
            color: #f4f6f4;
            border: 1px solid rgba(255,255,255,0.08);
            box-shadow: var(--shadow-soft);
        }

        .metric-card-light {
            background: linear-gradient(180deg, rgba(255,255,255,0.78), rgba(249,242,229,0.94));
            color: var(--ink);
            border: 1px solid var(--line);
            box-shadow: var(--shadow-soft);
        }

        .metric-card-accent {
            background: linear-gradient(180deg, rgba(234, 244, 239, 0.98) 0%, rgba(223, 237, 231, 0.98) 100%);
            color: var(--ink);
            border: 1px solid rgba(47, 107, 87, 0.18);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.72), var(--shadow-soft);
            position: relative;
            overflow: hidden;
        }

        .metric-card-accent::before {
            content: "";
            position: absolute;
            inset: 0 0 auto 0;
            height: 3px;
            background: #2f6b57;
        }

        .metric-kicker {
            text-transform: uppercase;
            letter-spacing: 0.16em;
            font-size: 0.66rem;
            opacity: 0.72;
            margin-bottom: 0.45rem;
        }

        .metric-value {
            font-size: 1.72rem;
            line-height: 1.04;
            font-weight: 700;
            margin-bottom: 0.35rem;
            overflow-wrap: anywhere;
        }

        .metric-caption {
            font-size: 0.9rem;
            line-height: 1.5;
            color: inherit;
            opacity: 0.84;
            overflow-wrap: anywhere;
        }

        .caption-note {
            font-size: 0.98rem;
            line-height: 1.55;
            color: #1d2a25;
            margin-top: 1rem;
            padding: 0.9rem 1rem;
            border-radius: 14px;
            background: linear-gradient(180deg, rgba(234, 244, 239, 0.98) 0%, rgba(223, 237, 231, 0.98) 100%);
            border: 1px solid rgba(47, 107, 87, 0.18);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.72);
        }

        .caption-note strong {
            display: block;
            font-size: 1.02rem;
            font-weight: 700;
            color: #17352d;
        }

        .pill {
            display: inline-block;
            padding: 0.24rem 0.58rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            margin-right: 0.35rem;
            margin-bottom: 0.35rem;
            border: 1px solid var(--line);
            background: rgba(255,255,255,0.55);
            color: var(--steel);
        }

        .pill-green, .pill-amber, .pill-rust {
            background: rgba(255,255,255,0.58);
            color: var(--steel);
            border-color: var(--line);
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: rgba(255, 255, 255, 0.62);
            border-radius: 999px;
            padding: 0.4rem;
            border: 1px solid var(--line);
            flex-wrap: wrap;
            box-shadow: var(--shadow-soft);
            width: 100%;
            margin: 0 0 0.8rem 0;
            justify-content: stretch;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: 0.62rem 1.05rem;
            font-weight: 600;
            border: none !important;
            color: var(--ink) !important;
            flex: 1 1 0;
            min-width: 0;
            justify-content: center;
            text-align: center;
            transition: background-color 0.18s ease, color 0.18s ease;
            -webkit-tap-highlight-color: transparent;
        }

        .stTabs [data-baseweb="tab"]:hover,
        .stTabs [data-baseweb="tab"]:focus,
        .stTabs [data-baseweb="tab"]:active {
            color: var(--ink) !important;
            border: none !important;
            box-shadow: none !important;
            outline: none !important;
        }

        .stTabs [data-baseweb="tab"]:not([aria-selected="true"]):hover {
            background: rgba(255,255,255,0.32) !important;
        }

        .stTabs [aria-selected="true"] {
            background: linear-gradient(90deg, #2d6b57, #314e44) !important;
            color: #f6f8f5 !important;
        }

        .stTabs [aria-selected="true"] p,
        .stTabs [aria-selected="true"] span,
        .stTabs [aria-selected="true"] div {
            color: #f6f8f5 !important;
        }

        .stTabs [data-baseweb="tab-highlight"] {
            display: none !important;
        }

        .stTabs [data-baseweb="tab-panel"] {
            padding-top: 0.8rem;
        }

        [data-testid="stDataFrame"], [data-testid="stImage"], .app-table-shell {
            border-radius: 18px;
            overflow: hidden;
            border: 1px solid var(--line);
            background: var(--table-shell);
            box-shadow: var(--shadow-soft);
        }

        [data-testid="stImage"] {
            margin-top: 0.2rem;
            margin-bottom: 0.25rem;
        }

        [data-testid="stDataFrame"],
        .app-table-shell {
            margin-top: 0.35rem;
            border-color: var(--table-border);
            background: var(--table-shell);
        }

        .app-table-shell {
            width: 100%;
        }

        .app-table-scroll {
            overflow: auto;
        }

        .app-table {
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            color: var(--table-text);
            font-size: 0.92rem;
            line-height: 1.4;
        }

        .app-table thead th {
            background: var(--table-header);
            color: var(--table-text);
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.68rem;
            font-weight: 700;
            padding: 0.72rem 0.8rem;
            text-align: left;
            border-bottom: 1px solid var(--table-border);
            position: sticky;
            top: 0;
            z-index: 1;
        }

        .app-table tbody td {
            background: var(--table-cell);
            color: var(--table-text);
            padding: 0.72rem 0.8rem;
            border-bottom: 1px solid var(--table-border);
            vertical-align: top;
        }

        .app-table tbody tr:nth-child(even) td {
            background: var(--table-cell-soft);
        }

        .app-table tbody tr:hover td {
            background: color-mix(in srgb, var(--table-cell-soft) 82%, var(--table-accent-soft));
        }

        .app-table th:first-child,
        .app-table td:first-child {
            padding-left: 0.95rem;
        }

        .app-table th:last-child,
        .app-table td:last-child {
            padding-right: 0.95rem;
        }

        .app-table tbody tr:last-child td {
            border-bottom: none;
        }

        [data-testid="stDataFrame"] [data-testid="stDataFrameResizable"] {
            border-color: var(--table-border) !important;
            background: var(--table-shell) !important;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.14);
        }

        [data-testid="stDataFrame"] button,
        [data-testid="stDataFrame"] input {
            background: var(--table-header) !important;
            color: var(--table-text) !important;
            border-color: var(--table-border) !important;
        }

        .sidebar-panel {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 16px;
            padding: 1rem;
            margin-bottom: 0.9rem;
        }

        .sidebar-kpi-grid {
            display: grid;
            gap: 0.55rem;
            margin-top: 0.7rem;
        }

        .sidebar-kpi {
            background: rgba(255,255,255,0.05);
            border-radius: 12px;
            padding: 0.55rem 0.65rem;
            border: 1px solid rgba(255,255,255,0.07);
        }

        .sidebar-kpi-label {
            text-transform: uppercase;
            letter-spacing: 0.16em;
            font-size: 0.64rem;
            opacity: 0.7;
            margin-bottom: 0.18rem;
        }

        .sidebar-kpi-value {
            font-size: 0.98rem;
            font-weight: 700;
            line-height: 1.25;
            overflow-wrap: anywhere;
        }

        .sidebar-list {
            margin: 0.1rem 0 0 0;
            padding-left: 1rem;
        }

        .sidebar-list li {
            margin-bottom: 0.45rem;
            color: rgba(245,239,226,0.84);
        }

        .footer-note {
            color: var(--ink-soft);
            font-size: 0.85rem;
            border-top: 1px solid var(--line);
            padding-top: 1rem;
            margin-top: 1.1rem;
        }

        .mini-note {
            font-size: 0.82rem;
            color: var(--ink-soft);
        }

        .stSelectbox label, .stSlider label {
            color: var(--ink-soft) !important;
            font-size: 0.74rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }

        .stMultiSelect [data-baseweb="select"] > div {
            background: rgba(255,255,255,0.78) !important;
            border: 1px solid var(--line) !important;
            border-radius: 16px !important;
            box-shadow: none !important;
        }

        .stMultiSelect [data-baseweb="tag"] {
            background: #3b6f60 !important;
            border: 1px solid rgba(29, 58, 48, 0.28) !important;
            color: #f6f8f5 !important;
            border-radius: 12px !important;
            box-shadow: none !important;
        }

        .stMultiSelect [data-baseweb="tag"] span,
        .stMultiSelect [data-baseweb="tag"] svg {
            color: #f6f8f5 !important;
            fill: #f6f8f5 !important;
        }

        .stMultiSelect [data-baseweb="select"] input {
            color: var(--ink) !important;
        }

        .stMultiSelect button[title="Clear all"],
        .stMultiSelect [aria-label*="close by backspace"] {
            color: #24463d !important;
        }

        .stSlider [data-baseweb="slider"] > div:first-child > div {
            filter: hue-rotate(115deg) saturate(0.65) brightness(0.88) !important;
        }

        .stSlider [data-baseweb="slider"] [data-testid="stSliderTickBarMax"] {
            background: rgba(201, 190, 176, 0.72) !important;
        }

        .stSlider [data-baseweb="slider"] [role="slider"] {
            background: #3b6f60 !important;
            border: 2px solid rgba(255, 248, 239, 0.96) !important;
            border-radius: 999px !important;
            box-shadow: none !important;
        }

        .stSlider [data-testid="stSliderThumbValue"] {
            color: #3b6f60 !important;
            font-weight: 700 !important;
        }

        .stDownloadButton > button {
            border-radius: 14px;
            border: 1px solid var(--line);
            background: rgba(255,255,255,0.72);
            color: var(--ink);
            font-weight: 600;
            padding: 0.72rem 0.95rem;
            transition: border-color 0.18s ease, box-shadow 0.18s ease, background-color 0.18s ease, color 0.18s ease;
        }

        .stDownloadButton > button:hover {
            border-color: rgba(47, 107, 87, 0.36);
            background: rgba(255,255,255,0.86);
            color: #24463d;
        }

        .stDownloadButton > button:focus,
        .stDownloadButton > button:focus-visible,
        .stDownloadButton > button:active {
            border-color: #2f6b57 !important;
            color: #24463d !important;
            box-shadow: 0 0 0 0.16rem rgba(47, 107, 87, 0.18) !important;
            outline: none !important;
            background: rgba(246, 250, 247, 0.96) !important;
        }

        .stExpander {
            border: 1px solid var(--line) !important;
            border-radius: 16px !important;
            background: rgba(255,255,255,0.66);
            overflow: hidden;
        }

        .stExpander summary {
            border-radius: 16px;
            transition: background-color 0.18s ease, box-shadow 0.18s ease, color 0.18s ease;
            color: var(--ink) !important;
            list-style: none !important;
            position: relative;
            padding-right: 3.1rem !important;
        }

        .stExpander summary,
        .stExpander summary * {
            color: var(--ink) !important;
        }

        .stExpander summary::-webkit-details-marker {
            display: none !important;
        }

        .stExpander summary svg {
            display: none !important;
        }

        .stExpander details summary::after {
            content: "▸";
            position: absolute;
            right: 1.15rem;
            top: 50%;
            transform: translateY(-50%);
            color: #24463d;
            font-size: 1.05rem;
            line-height: 1;
            font-weight: 700;
        }

        .stExpander details[open] summary::after {
            content: "▾";
            color: #2f6b57;
        }

        .stExpander summary:hover {
            background: rgba(47, 107, 87, 0.06);
            color: #24463d !important;
        }

        .stExpander summary:hover,
        .stExpander summary:hover * {
            color: #24463d !important;
        }

        .stExpander summary:focus,
        .stExpander summary:focus-visible,
        .stExpander summary:active {
            outline: none !important;
            box-shadow: inset 0 0 0 1px rgba(47, 107, 87, 0.22), 0 0 0 0.16rem rgba(47, 107, 87, 0.12) !important;
            background: rgba(47, 107, 87, 0.08) !important;
            color: #24463d !important;
        }

        .stExpander summary:focus,
        .stExpander summary:focus *,
        .stExpander summary:focus-visible,
        .stExpander summary:focus-visible *,
        .stExpander summary:active,
        .stExpander summary:active * {
            color: #24463d !important;
        }

        .stExpander summary:focus::after,
        .stExpander summary:focus-visible::after,
        .stExpander summary:active::after {
            color: #2f6b57 !important;
        }

        /* Streamlit no permite envolver widgets nativos dentro del HTML abierto/cerrado;
           estos marcadores terminan renderizando tarjetas vacías. */
        .element-container:has(div.section-card:empty) {
            display: none;
        }

        @media (max-width: 1200px) {
            .hero-grid, .summary-grid, .hero-funnel {
                grid-template-columns: 1fr;
            }

            .action-grid, .story-inline-grid, .stage-grid, .funnel-grid, .metric-grid-4 {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }

            .summary-grid > div:first-child {
                grid-row: auto;
            }
        }

        @media (max-width: 840px) {
            h1 {
                font-size: 2.55rem !important;
                max-width: none;
                white-space: normal;
            }

            .hero-grid, .summary-grid, .action-grid, .story-inline-grid, .stage-grid, .funnel-grid, .metric-grid-4 {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_playbook_offer(row: pd.Series) -> str:
    first_discount = pd.to_numeric(row.get("first_revision_discount_pct", 0.0), errors="coerce")
    second_discount = pd.to_numeric(row.get("second_revision_discount_pct", 0.0), errors="coerce")
    warranty_extension = bool(row.get("warranty_extension_offer", False))
    second_vehicle = bool(row.get("second_vehicle_offer", False))

    offers: list[str] = []
    if pd.notna(first_discount) and first_discount > 0:
        offers.append(f"1a revision {fmt_pct(first_discount)}")
    if pd.notna(second_discount) and second_discount > 0:
        offers.append(f"2a revision {fmt_pct(second_discount)}")
    if warranty_extension:
        offers.append("extension de garantia")
    if second_vehicle:
        offers.append("mencion 1000 EUR segundo vehiculo")
    if not offers:
        offers.append("sin incentivo economico directo")
    return " · ".join(offers)


@st.cache_data(show_spinner=False)
def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def render_table(
    data: pd.DataFrame | pd.Series | list[dict[str, object]] | dict[str, object],
    *,
    use_container_width: bool = True,
    hide_index: bool = False,
    height: int | None = None,
    **_: object,
) -> None:
    if isinstance(data, pd.Series):
        frame = data.to_frame()
    elif isinstance(data, pd.DataFrame):
        frame = data.copy()
    else:
        frame = pd.DataFrame(data)

    frame = frame.where(pd.notna(frame), "")
    shell_classes = "app-table-shell"
    if height is not None:
        shell_classes += " app-table-scroll"

    inline_style: list[str] = []
    if use_container_width:
        inline_style.append("width:100%;")
    if height is not None:
        inline_style.append(f"max-height:{height}px;")

    st.markdown(
        f'<div class="{shell_classes}" style="{" ".join(inline_style)}">{frame.to_html(index=not hide_index, classes="app-table", border=0)}</div>',
        unsafe_allow_html=True,
    )


st.dataframe = render_table  # type: ignore[assignment]


def fmt_pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def fmt_int(value: float | int) -> str:
    return f"{int(value):,}".replace(",", ".")


def fmt_eur(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f} EUR".replace(",", "X").replace(".", ",").replace("X", ".")


def humanize_model_name(model_name: str | None) -> str:
    if not model_name:
        return "N/D"

    explicit_labels = {
        "logistic_regression_ohe_balanced": "Regresión logística balanceada",
        "random_forest_ohe_balanced_deep": "Random Forest profundo",
        "random_forest_ohe_calibrated": "Random Forest calibrado",
        "random_forest_ohe_calibrated_sigmoid_deeper": "Random Forest calibrado profundo",
        "random_forest_ohe_calibrated_sigmoid_conservative": "Random Forest calibrado conservador",
        "random_forest_ohe_calibrated_isotonic": "Random Forest calibrado isotónico",
        "xgboost_ohe_balanced_base": "XGBoost base balanceado",
        "xgboost_ohe_balanced_tuned": "XGBoost ajustado",
        "xgboost_ohe_balanced_tuned_regularized": "XGBoost ajustado regularizado",
        "xgboost_ohe_balanced_tuned_deeper": "XGBoost ajustado profundo",
        "xgboost_ohe_balanced_tuned_conservative": "XGBoost ajustado conservador",
        "xgboost_ohe_calibrated_sigmoid": "XGBoost calibrado",
        "segmented_xgboost_by_model_group": "XGBoost segmentado por gama",
        "catboost_balanced": "CatBoost balanceado",
        "catboost_balanced_tuned": "CatBoost ajustado",
        "catboost_balanced_tuned_regularized": "CatBoost ajustado regularizado",
        "catboost_balanced_tuned_deeper": "CatBoost ajustado profundo",
        "survival_aft_xgboost_calibrated": "XGBoost survival AFT calibrado",
    }
    if model_name in explicit_labels:
        return explicit_labels[model_name]

    normalized = model_name.replace("_", " ")
    normalized = normalized.replace(" ohe ", " ")
    normalized = normalized.replace("xgboost", "XGBoost")
    normalized = normalized.replace("catboost", "CatBoost")
    normalized = normalized.replace("random forest", "Random Forest")
    normalized = normalized.replace("logistic regression", "Regresión logística")
    normalized = normalized.replace("balanced", "balanceado")
    normalized = normalized.replace("tuned", "ajustado")
    normalized = normalized.replace("calibrated", "calibrado")
    normalized = normalized.replace("sigmoid", "sigmoide")
    normalized = normalized.replace("deeper", "profundo")
    normalized = normalized.replace("conservative", "conservador")
    normalized = normalized.replace("regularized", "regularizado")
    normalized = normalized.replace("isotonic", "isotónico")
    return " ".join(normalized.split())


def render_metric_card(
    title: str, value: str, caption: str, *, dark: bool = False, accent: bool = False
) -> None:
    klass = metric_card_class(dark=dark, accent=accent)
    st.markdown(
        metric_card_html(title, value, caption, klass),
        unsafe_allow_html=True,
    )


def metric_card_class(*, dark: bool = False, accent: bool = False) -> str:
    if accent:
        return "metric-card-accent"
    return "metric-card-dark" if dark else "metric-card-light"


def metric_card_html(title: str, value: str, caption: str, klass: str) -> str:
    return f"""
    <div class="metric-card {klass}">
        <div class="metric-kicker">{title}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-caption">{caption}</div>
    </div>
    """


def highlight_strategy_text(text: str) -> str:
    highlighted = html.escape(text)
    placeholders = {
        "MEDIO_ALTO": "__SEGMENT_0__",
        "CRITICO": "__SEGMENT_1__",
        "ALTO": "__SEGMENT_2__",
        "BAJO": "__SEGMENT_3__",
    }
    for raw, placeholder in placeholders.items():
        highlighted = highlighted.replace(raw, placeholder)
    for raw, placeholder in placeholders.items():
        highlighted = highlighted.replace(
            placeholder,
            f'<span style="color: #1f5b49; font-weight: 700;">{raw}</span>',
        )
    return highlighted


def render_process_step(code: str, title: str, body: str) -> str:
    return (
        f'<div class="stage-card">'
        f'<div class="stage-code">{code}</div>'
        f'<div class="stage-name">{title}</div>'
        f'<div class="stage-copy">{body}</div>'
        f"</div>"
    )


def render_section_lead(kicker: str, title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="section-lead">
            <div class="section-kicker">{kicker}</div>
            <div class="section-title">{title}</div>
            <div class="section-copy">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_line_chart(
    data: pd.DataFrame,
    x_col: str,
    series: list[str],
    *,
    colors: list[str],
    percent_axis: bool = False,
    euro_axis: bool = False,
    y_limits: tuple[float, float] | None = None,
    figure_size: tuple[float, float] = (8.8, 3.2),
    point_annotations: list[tuple[float, float, str, str]] | None = None,
    legend_loc: str = "upper left",
    legend_bbox_to_anchor: tuple[float, float] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=figure_size)
    fig.patch.set_alpha(0)
    ax.set_facecolor((1, 1, 1, 0))

    for column, color in zip(series, colors):
        ax.plot(data[x_col], data[column], marker="o", linewidth=2.6, color=color, label=column)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c9beb0")
    ax.spines["bottom"].set_color("#c9beb0")
    ax.tick_params(axis="both", colors="#55625c", labelsize=10)
    ax.grid(axis="y", color="#d8cfc0", alpha=0.4, linewidth=0.8)
    ax.legend(frameon=False, loc=legend_loc, bbox_to_anchor=legend_bbox_to_anchor)

    if percent_axis:
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    if euro_axis:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: fmt_eur(value)))
    if y_limits is not None:
        ax.set_ylim(*y_limits)
    if point_annotations:
        for x_value, y_value, label, color in point_annotations:
            ax.text(
                x_value,
                y_value,
                label,
                ha="center",
                va="bottom",
                fontsize=9,
                color=color,
                fontweight="bold",
            )

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_segment_distribution_chart(data: pd.DataFrame) -> None:
    segment_order = ["CRITICO", "ALTO", "MEDIO_ALTO", "BAJO"]
    palette = {
        "CRITICO": "#24463d",
        "ALTO": "#4f8a78",
        "MEDIO_ALTO": "#9c7a43",
        "BAJO": "#c8b28b",
    }
    chart = data.copy()
    chart["segmento_riesgo"] = chart["segmento_riesgo"].astype(str)
    chart["clientes"] = pd.to_numeric(chart["clientes"], errors="coerce").fillna(0.0)
    chart["share_clientes"] = pd.to_numeric(chart["share_clientes"], errors="coerce").fillna(0.0)
    chart["segment_sort"] = chart["segmento_riesgo"].map({segment: idx for idx, segment in enumerate(segment_order)}).fillna(99)
    chart = chart.sort_values("segment_sort")

    fig, ax = plt.subplots(figsize=(8.8, 3.8))
    fig.patch.set_alpha(0)
    ax.set_facecolor((1, 1, 1, 0))

    bars = ax.bar(
        chart["segmento_riesgo"],
        chart["clientes"],
        color=[palette.get(segment, "#7f8c88") for segment in chart["segmento_riesgo"]],
        width=0.62,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c9beb0")
    ax.spines["bottom"].set_color("#c9beb0")
    ax.tick_params(axis="both", colors="#55625c", labelsize=10)
    ax.grid(axis="y", color="#d8cfc0", alpha=0.4, linewidth=0.8)
    ax.set_ylabel("Clientes", color="#55625c")

    max_clients = max(chart["clientes"].max(), 1.0)
    ax.set_ylim(0, max_clients * 1.18)

    for bar, share in zip(bars, chart["share_clientes"]):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + max_clients * 0.025,
            f"{fmt_pct(share)}",
            ha="center",
            va="bottom",
            fontsize=10,
            color="#24463d",
            fontweight="bold",
        )

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def render_process_flow(
    eda: dict,
    preprocessing: dict,
    features: dict,
    training: dict,
    evaluation: dict,
    prediction: dict,
    strategy: dict,
) -> None:
    best_model_label = humanize_model_name(training["best_model_name"])
    stages = [
        ("00", "EDA", f"{fmt_int(eda['historical_rows'])} hist. / {fmt_int(eda['new_clients_rows'])} nuevos"),
        (
            "01",
            "Preprocessing",
            f"{fmt_int(preprocessing['row_counts']['historical_clean'])} filas limpias y {fmt_int(len(preprocessing['model_candidate_columns']))} candidatas",
        ),
        (
            "02",
            "Features",
            f"{fmt_int(features['selected_feature_count'])} features finales ({fmt_int(features['numeric_feature_count'])} num., {fmt_int(features['categorical_feature_count'])} cat.)",
        ),
        ("03", "Training", f"Modelo: {best_model_label}"),
        ("04", "Threshold", f"{evaluation['recommended_threshold_strategy']['threshold']:.3f} recomendado"),
        ("05", "Scoring", f"{fmt_int(prediction['new_clients_scored'])} clientes evaluados"),
        ("06", "Strategy", f"{fmt_int(strategy['campaign_active_clients'])} campañas activas"),
    ]
    stage_cards = "".join(render_process_step(code, title, body) for code, title, body in stages)
    st.markdown(
        f"""
        <div class="stage-rail">
            <div class="section-kicker">Mapa de lectura</div>
            <div class="section-title">De la señal de churn a la decisión comercial</div>
            <div class="section-copy">
                El recorrido está ordenado para que primero entiendas la decisión, luego valides el modelo y por último
                bajes a evidencia operativa. Cada bloque responde a una pregunta concreta y evita mezclar análisis con anexos.
            </div>
            <div class="stage-grid">{stage_cards}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(training: dict, evaluation: dict, prediction: dict, strategy: dict) -> None:
    roi_with_cltv = (
        strategy["expected_total_value_eur"] / strategy["expected_at_risk_spend_total_eur"]
        if strategy["expected_at_risk_spend_total_eur"] > 0
        else 0.0
    )
    active_cltv_total = strategy.get(
        "active_cltv_total_eur",
        strategy.get("average_active_cltv_eur", 0.0) * strategy.get("campaign_active_clients", 0),
    )
    downside = strategy.get("scenario_sensitivity", {}).get("downside", {})
    downside_value = downside.get("expected_total_value_eur", strategy["expected_total_value_eur"])
    recommended = evaluation["recommended_threshold_strategy"]
    focus_clients = sum(
        segment["clientes"]
        for segment in prediction.get("segment_distribution", [])
        if segment.get("segmento_riesgo") in {"CRITICO", "ALTO"}
    )
    best_model_label = humanize_model_name(training["best_model_name"])
    focus_share = focus_clients / prediction["new_clients_scored"] if prediction["new_clients_scored"] else 0.0
    filtered_out = prediction["clients_above_recommended_threshold"] - strategy["campaign_active_clients"]
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-grid">
                <div>
                    <div class="pill pill-green">Retención posventa en automoción</div>
                    <div class="pill pill-amber">Decisión económica explicable</div>
                    <div class="pill pill-rust">Priorización con CLTV</div>
                    <div class="hero-eyebrow">Decision Console</div>
                    <h1>Qué clientes activar para retener valor</h1>
                    <div class="hero-note">
                        La lectura principal de esta consola no es el score aislado, sino el filtro completo: de
                        <strong>{fmt_int(prediction["new_clients_scored"])} clientes evaluados</strong> a una base final de
                        <strong>{fmt_int(strategy["campaign_active_clients"])} campañas</strong> con valor esperado positivo,
                        prioridad comercial y CLTV estimado.
                    </div>
                </div>
                <div class="action-grid">
                    <div class="action-card action-card-primary">
                        <div class="action-label">Decisión final</div>
                        <div class="action-value">{fmt_int(strategy["campaign_active_clients"])} campañas</div>
                        <div class="action-copy">Base accionable tras aplicar threshold, rentabilidad y prioridad económica.</div>
                    </div>
                    <div class="action-card">
                        <div class="action-label">Recall</div>
                        <div class="action-value">{fmt_pct(recommended["holdout_metrics"]["recall"])}</div>
                        <div class="action-copy">Se consigue con threshold operativo de {recommended["threshold"]:.3f} sin disparar ruido comercial.</div>
                    </div>
                    <div class="action-card">
                        <div class="action-label">Valor esperado total</div>
                        <div class="action-value">{fmt_eur(strategy["expected_total_value_eur"])}</div>
                        <div class="action-copy">La cifra actual refleja el margen incremental esperado del plan. CLTV estimado agregado: {fmt_eur(active_cltv_total)}. Escenario downside: {fmt_eur(downside_value)}. ROI del plan: {roi_with_cltv:.2f}.</div>
                    </div>
                </div>
                <div class="hero-aside">
                    <div class="hero-funnel">
                        <div>
                            <p class="aside-title">Embudo de decisión</p>
                            <div class="aside-copy">
                                El panel separa score bruto, elegibilidad económica y activación comercial final para que la lógica de negocio se vea de un vistazo.
                            </div>
                            <ul class="focus-list">
                                <li><strong>Modelo predictivo:</strong> {best_model_label}</li>
                                <li><strong>Foco de riesgo:</strong> {fmt_int(focus_clients)} clientes críticos o altos ({fmt_pct(focus_share)})</li>
                                <li><strong>Recall holdout:</strong> {fmt_pct(recommended["holdout_metrics"]["recall"])}</li>
                                <li><strong>CLTV estimado agregado:</strong> {fmt_eur(active_cltv_total)}</li>
                                <li><strong>Disciplina comercial:</strong> sin campañas activas por debajo del threshold recomendado</li>
                            </ul>
                        </div>
                        <div class="funnel-grid">
                            <div class="funnel-step">
                                <div class="funnel-label">Cohorte evaluada</div>
                                <div class="funnel-value">{fmt_int(prediction["new_clients_scored"])}</div>
                                <div class="funnel-copy">Entrada completa del pipeline de scoring.</div>
                            </div>
                            <div class="funnel-step">
                                <div class="funnel-label">Superan threshold</div>
                                <div class="funnel-value">{fmt_int(prediction["clients_above_recommended_threshold"])}</div>
                                <div class="funnel-copy">Riesgo suficiente para pasar a evaluación comercial.</div>
                            </div>
                            <div class="funnel-step">
                                <div class="funnel-label">Excluidos por negocio</div>
                                <div class="funnel-value">{fmt_int(filtered_out)}</div>
                                <div class="funnel-copy">Casos que no justifican activación por valor esperado o prioridad.</div>
                            </div>
                            <div class="funnel-step">
                                <div class="funnel-label">Base final</div>
                                <div class="funnel-value">{fmt_int(strategy["campaign_active_clients"])}</div>
                                <div class="funnel-copy">Clientes únicos incluidos en el journey comercial actual.</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(training: dict, evaluation: dict, prediction: dict, strategy: dict) -> None:
    roi_with_cltv = (
        strategy["expected_total_value_eur"] / strategy["expected_at_risk_spend_total_eur"]
        if strategy["expected_at_risk_spend_total_eur"] > 0
        else 0.0
    )
    active_cltv_total = strategy.get(
        "active_cltv_total_eur",
        strategy.get("average_active_cltv_eur", 0.0) * strategy.get("campaign_active_clients", 0),
    )
    downside = strategy.get("scenario_sensitivity", {}).get("downside", {})
    downside_value = downside.get("expected_total_value_eur", strategy["expected_total_value_eur"])
    recommended = evaluation["recommended_threshold_strategy"]
    filtered_out = prediction["clients_above_recommended_threshold"] - strategy["campaign_active_clients"]
    best_model_label = humanize_model_name(training["best_model_name"])
    focus_segments = [
        segment
        for segment in prediction.get("segment_distribution", [])
        if segment.get("segmento_riesgo") in {"CRITICO", "ALTO"}
    ]
    focus_clients = sum(segment["clientes"] for segment in focus_segments)
    focus_share = sum(segment["share_clientes"] for segment in focus_segments)
    premium_share = (
        strategy["premium_active_clients"] / strategy["campaign_active_clients"]
        if strategy["campaign_active_clients"]
        else 0.0
    )
    oot_metrics = training.get("out_of_time_metrics")
    oot_year_label = oot_metrics["holdout_year"] if oot_metrics else "más reciente"
    oot_roc_label = f"{oot_metrics['roc_auc']:.4f}" if oot_metrics else "N/D"
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card(
            "Holdout ROC-AUC",
            f"{training['holdout_metrics']['roc_auc']:.4f}",
            "Discriminación global del modelo operativo en la muestra de holdout.",
            accent=True,
        )
    with col2:
        render_metric_card(
            "Holdout PR-AUC",
            f"{training['holdout_metrics']['average_precision']:.4f}",
            "Métrica principal por desbalance de churn; resume calidad de ranking.",
        )
    with col3:
        render_metric_card(
            "Base sobre threshold",
            fmt_int(prediction["clients_above_recommended_threshold"]),
            "Clientes que superan el threshold antes del filtro final de rentabilidad.",
        )
    with col4:
        render_metric_card(
            "ROI del plan",
            f"{roi_with_cltv:.2f}",
            "Margen incremental esperado del plan dividido por gasto controlable total.",
            accent=True,
        )

    st.markdown(
        f"""
        <div class="summary-grid">
            <div class="story-card story-card-featured">
                <div class="story-card-lead">
                    <div class="section-kicker">Lectura ejecutiva</div>
                    <div class="story-title">Qué hacer y por qué esta lectura aguanta</div>
                    <div class="story-body">
                        La recomendación no busca activar a todos los clientes con riesgo. Se queda con la parte de la cohorte donde la intervención sigue siendo rentable después de aplicar coste, prioridad comercial y CLTV estimado.
                    </div>
                </div>
                <div class="story-inline-grid">
                    <div class="story-inline-stat story-inline-stat-dark">
                        <div class="story-inline-label">Modelo predictivo</div>
                        <div class="story-inline-value">{best_model_label}</div>
                        <div class="story-inline-copy">Se usa porque combina buena discriminación con probabilidades más estables para negocio.</div>
                    </div>
                    <div class="story-inline-stat">
                        <div class="story-inline-label">Threshold</div>
                        <div class="story-inline-value">{recommended["threshold"]:.3f}</div>
                        <div class="story-inline-copy">Endurece la base operativa, mejora precisión y mantiene un recall todavía defendible ({fmt_pct(recommended["holdout_metrics"]["recall"])}).</div>
                    </div>
                    <div class="story-inline-stat">
                        <div class="story-inline-label">Valor defendible</div>
                        <div class="story-inline-value">{fmt_eur(strategy["expected_total_value_eur"])}</div>
                        <div class="story-inline-copy">La base activa acumula {fmt_eur(active_cltv_total)} de CLTV estimado y el margen incremental esperado baja a {fmt_eur(downside_value)} en downside.</div>
                    </div>
                </div>
                <div class="insight-note">
                    La política actual usa un threshold deliberadamente mucho más estricto que el económico para ganar precisión y limpiar falsos positivos; después añade filtros de rentabilidad y exige valor positivo incluso en escenario downside.
                </div>
            </div>
            <div class="story-card">
                <div class="section-kicker">Paso crítico</div>
                <div class="story-title">Qué cambia entre score y acción</div>
                <div class="story-value">{fmt_int(filtered_out)} clientes se quedan fuera</div>
                <ul class="story-list">
                    <li>{fmt_int(prediction["clients_above_recommended_threshold"])} clientes superan el threshold.</li>
                    <li>{fmt_int(strategy["campaign_active_clients"])} terminan en campaña real y rentable.</li>
                    <li>La depuración final la decide el valor esperado, no solo la probabilidad de churn.</li>
                </ul>
            </div>
                <div class="story-card story-card-accent">
                    <div class="section-kicker">Señales de foco</div>
                    <div class="story-title">Qué conviene vigilar ahora</div>
                    <ul class="story-list">
                        <li><strong>Núcleo de riesgo:</strong> {fmt_int(focus_clients)} clientes, el {fmt_pct(focus_share)} de la cohorte, concentran la mayor presión de churn y siguen marcando la prioridad comercial.</li>
                        <li><strong>Estabilidad en el tiempo:</strong> en la cohorte {oot_year_label} el modelo sigue separando bien clientes con y sin churn (ROC-AUC {oot_roc_label}), aunque con menos señal porque ese periodo tiene menor churn de base.</li>
                        <li><strong>Activación final:</strong> la acción real se restringe a clientes por encima del threshold; el resto queda en observación, no en campaña activa.</li>
                        <li><strong>Valor premium:</strong> {fmt_int(strategy["premium_active_clients"])} clientes premium ya entran en campaña; son el {fmt_pct(premium_share)} de la base activable y concentran más valor por acierto.</li>
                    </ul>
                </div>
            </div>
        """,
        unsafe_allow_html=True,
    )


def render_eda_tab(eda: dict) -> None:
    render_section_lead(
        "00 · Dato raw",
        "Calidad del dato de entrada",
        "Esta etapa valida si histórico y nuevos clientes comparten un contrato mínimo usable. Aquí importa detectar faltantes, desalineaciones de esquema y sesgos de origen antes de tocar el dato.",
    )
    metric1, metric2, metric3, metric4 = st.columns(4)
    with metric1:
        render_metric_card(
            "Historico raw",
            fmt_int(eda["historical_rows"]),
            f"{fmt_int(eda['historical_columns'])} columnas antes de preprocessing.",
            dark=True,
        )
    with metric2:
        render_metric_card(
            "Nuevos raw",
            fmt_int(eda["new_clients_rows"]),
            f"{fmt_int(eda['new_clients_columns'])} columnas en scoring de entrada.",
        )
    with metric3:
        render_metric_card(
            "Columnas compartidas",
            fmt_int(eda["shared_columns_between_historical_and_new"]),
            "Intersección de esquema entre histórico y nuevos clientes.",
        )
    with metric4:
        render_metric_card(
            "CODE repetido",
            fmt_int(eda["historical_duplicate_code_rows"] + eda["new_clients_duplicate_code_rows"]),
            "Indica si el mismo registro aparece en más de una fila.",
            dark=True,
        )

    st.markdown("")
    st.markdown('<div class="section-card simulation-control-card">', unsafe_allow_html=True)
    st.markdown("### Calidad de Dato Inicial")
    hist_missing = load_csv(EDA_TABLE_DIR / "historical_column_profile.csv").head(18).copy()
    new_missing = load_csv(EDA_TABLE_DIR / "new_clients_column_profile.csv").head(18).copy()
    for frame in (hist_missing, new_missing):
        frame["missing_pct"] = frame["missing_pct"].map(lambda v: fmt_pct(v))
        frame["missing_rows"] = frame["missing_rows"].map(fmt_int)
        frame["non_null_rows"] = frame["non_null_rows"].map(fmt_int)
        frame["nunique"] = frame["nunique"].map(fmt_int)
    subleft, subright = st.columns(2)
    with subleft:
        st.markdown("**Histórico**: columnas con más faltantes")
        st.dataframe(
            hist_missing[["column", "missing_pct", "missing_rows", "non_null_rows", "nunique"]],
            use_container_width=True,
            hide_index=True,
            height=520,
        )
    with subright:
        st.markdown("**Nuevos clientes**: columnas con más faltantes")
        st.dataframe(
            new_missing[["column", "missing_pct", "missing_rows", "non_null_rows", "nunique"]],
            use_container_width=True,
            hide_index=True,
            height=520,
        )
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Esquema Compartido vs Exclusivo")
    schema_df = load_csv(EDA_TABLE_DIR / "schema_comparison.csv").copy()
    schema_view = schema_df[~schema_df["in_historical"].eq(schema_df["in_new_clients"])].copy()
    if schema_view.empty:
        st.caption("No hay columnas exclusivas entre histórico y nuevos clientes.")
    else:
        st.dataframe(
            schema_view[["column", "in_historical", "in_new_clients", "historical_dtype", "new_clients_dtype"]],
            use_container_width=True,
            hide_index=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Target Histórico")
        st.image(str(EDA_DIR / "historical_target_distribution.png"), use_container_width=True)
        st.caption("Resume el desbalance de churn en la base histórica, que condiciona toda la lectura posterior del modelo.")
        st.markdown("</div>", unsafe_allow_html=True)
    with chart_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Mix Inicial")
        st.image(str(EDA_DIR / "top_models_raw.png"), use_container_width=True)
        st.caption("Enseña si la cohorte está concentrada en pocos modelos o si parte ya muy fragmentada desde origen.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    temporal_left, temporal_right = st.columns([1.05, 0.95])
    with temporal_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Patrón Temporal del Churn")
        st.image(str(EDA_DIR / "temporal_churn_patterns.png"), use_container_width=True)
        st.caption("Sirve para validar si el churn cambia con el tiempo y si habrá que vigilar deriva antes de pasar a entrenamiento.")
        st.markdown("</div>", unsafe_allow_html=True)
    with temporal_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Lectura Rápida del Raw")
        st.markdown(
            """
            - **Calidad mínima:** revisa faltantes, duplicados y coherencia de esquema antes de modelar.
            - **Tasa base:** el churn histórico marca el nivel real de dificultad del caso.
            - **Mix de modelos:** ayuda a detectar concentración o fragmentación de producto.
            - **Componente temporal:** si cambia el churn por cohorte, la validación temporal gana peso.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Hallazgos Clave del EDA")
    for item in eda.get("key_findings", []):
        st.markdown(f"- {item}")
    st.markdown("</div>", unsafe_allow_html=True)


def render_data_prep_tab(preprocessing: dict, features: dict, prediction: dict) -> None:
    render_section_lead(
        "01-02 · Contrato analítico",
        "Qué se limpia y qué acaba viendo el modelo",
        "Estas fases no reducen la cohorte. Aquí el trabajo es sobre columnas: 01 alinea histórico y scoring, aparta leakage y trazabilidad; 02 crea variables nuevas y cierra el set final que entra a entrenamiento e inferencia.",
    )
    governance_df = load_csv(FEATURE_TABLE_DIR / "feature_governance.csv").copy()
    selected_raw_df = governance_df[governance_df["status"] == "selected_raw"].copy()
    derived_df = governance_df[governance_df["status"] == "derived_feature"].copy()
    excluded_df = governance_df[governance_df["status"] == "excluded"].copy()

    historical_removed = (
        preprocessing["row_counts"]["historical_raw"] - preprocessing["row_counts"]["historical_clean"]
    )
    new_removed = preprocessing["row_counts"]["new_raw"] - preprocessing["row_counts"]["new_clean"]

    prep_exclusion_reasons = {
        "registro_id": "Identificador operativo; se conserva solo para trazabilidad.",
        "customer_id": "Identificador repetido; se reserva para validación por grupos.",
        "id_producto": "Identificador de producto; no aporta señal generalizable.",
        "codigo_postal": "Se reemplaza por el prefijo postal, más estable y menos granular.",
        "fecha_base": "Fecha de corte técnica, no comportamiento del cliente.",
        "days_last_service": "Leakage directo respecto a la definición del target.",
    }
    prep_exclusions_df = pd.DataFrame(
        {
            "column": preprocessing.get("recommended_exclusions_from_model", []),
            "motivo": [
                prep_exclusion_reasons.get(column, "Fuera del modelo base.")
                for column in preprocessing.get("recommended_exclusions_from_model", [])
            ],
        }
    )
    prep_flow_df = pd.DataFrame(
        [
            {
                "dataset": "Histórico",
                "raw": fmt_int(preprocessing["row_counts"]["historical_raw"]),
                "limpio": fmt_int(preprocessing["row_counts"]["historical_clean"]),
                "filas_eliminadas": fmt_int(historical_removed),
            },
            {
                "dataset": "Nuevos clientes",
                "raw": fmt_int(preprocessing["row_counts"]["new_raw"]),
                "limpio": fmt_int(preprocessing["row_counts"]["new_clean"]),
                "filas_eliminadas": fmt_int(new_removed),
            },
        ]
    )
    feature_mix_df = pd.DataFrame(
        [
            {
                "bloque": "Raw retenidas",
                "conteo": fmt_int(len(selected_raw_df)),
                "lectura": "Variables originales que pasan a producción sin derivación adicional.",
            },
            {
                "bloque": "Derivadas nuevas",
                "conteo": fmt_int(len(derived_df)),
                "lectura": "Variables creadas en 02 para enriquecer señal y estabilidad.",
            },
            {
                "bloque": "Excluidas del entrenamiento",
                "conteo": fmt_int(len(excluded_df)),
                "lectura": "Variables que no entran por leakage, temporalidad o indisponibilidad real.",
            },
        ]
    )

    contract_metric_cards = "".join(
        [
            metric_card_html(
                "Histórico 01",
                f"{fmt_int(preprocessing['row_counts']['historical_raw'])} -> {fmt_int(preprocessing['row_counts']['historical_clean'])}",
                f"Filas históricas antes y después de 01. Aquí quedan iguales: {fmt_int(historical_removed)} filas eliminadas.",
                metric_card_class(dark=True),
            ).strip(),
            metric_card_html(
                "Nuevos 01",
                f"{fmt_int(prediction['source_new_client_rows'])} -> {fmt_int(prediction['new_clients_scored'])}",
                f"Cohorte nueva antes y después de deduplicar por cliente. Se eliminan {fmt_int(prediction.get('duplicate_customer_rows_removed', 0))} filas repetidas.",
                metric_card_class(),
            ).strip(),
            metric_card_html(
                "Columnas candidatas",
                fmt_int(len(preprocessing["model_candidate_columns"])),
                "Son las columnas que sobreviven a 01 y pasan a 02 para decidir si entran o no al modelo final.",
                metric_card_class(),
            ).strip(),
            metric_card_html(
                "Set final modelo",
                fmt_int(features["selected_feature_count"]),
                f"Variables que sí ve el modelo al entrenar: {fmt_int(len(selected_raw_df))} raw retenidas + {fmt_int(len(derived_df))} derivadas.",
                metric_card_class(dark=True),
            ).strip(),
        ]
    )
    st.markdown(
        f'<div class="metric-grid-4">{contract_metric_cards}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("")
    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-title">Lectura Clave del Contrato</div>
            <ul class="story-list">
                <li><strong>No se eliminan clientes en 01-02:</strong> el histórico queda en <strong>{fmt_int(preprocessing["row_counts"]["historical_clean"])}</strong> filas y la cohorte nueva en <strong>{fmt_int(preprocessing["row_counts"]["new_clean"])}</strong>.</li>
                <li><strong>01 · Preprocessing</strong> limpia el contrato y aparta variables problemáticas: identifica leakage, separa trazabilidad y resuelve desajustes entre histórico y nuevos.</li>
                <li><strong>02 · Feature engineering</strong> parte de <strong>{fmt_int(len(preprocessing["model_candidate_columns"]))}</strong> columnas candidatas, crea <strong>{fmt_int(len(derived_df))}</strong> variables nuevas y deja <strong>{fmt_int(features["selected_feature_count"])}</strong> features finales.</li>
                <li><strong>Exclusión final de entrenamiento:</strong> <strong>{fmt_int(len(excluded_df))}</strong> columnas quedan fuera por temporalidad, leakage o no disponibilidad real en scoring.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")
    phase_left, phase_divider, phase_right = st.columns([1.0, 0.06, 1.0])
    with phase_left:
        st.markdown("### 01 · Preprocessing")
        st.markdown(
            """
            - Alinea el esquema entre histórico y nuevos clientes.
            - Normaliza faltantes y resuelve columnas que solo existen en una fuente.
            - Separa identificadores, trazabilidad y leakage antes del modelado.
            """
        )
        st.caption("Impacto real sobre filas")
        st.dataframe(prep_flow_df, use_container_width=True, hide_index=True)
        st.caption("Columnas apartadas ya en 01")
        st.dataframe(prep_exclusions_df, use_container_width=True, hide_index=True, height=230)
        st.markdown(
            f"""
            **Desajustes resueltos**

            - Solo en histórico raw: {", ".join(preprocessing["schema_alignment"]["only_in_historical_raw"])}
            - Solo en nuevos raw: {", ".join(preprocessing["schema_alignment"]["only_in_new_raw"])}
            """
        )
    with phase_divider:
        st.markdown('<div class="split-note"></div>', unsafe_allow_html=True)
    with phase_right:
        st.markdown("### 02 · Feature Engineering")
        st.markdown(
            """
            - Parte del contrato limpio y se queda solo con variables production-safe.
            - Añade ratios, banderas, segmentos y combinaciones para mejorar señal.
            - Cierra el set que verá el modelo tanto en training como en scoring real.
            """
        )
        st.caption("Composición del set final")
        st.dataframe(feature_mix_df, use_container_width=True, hide_index=True)
        st.caption("Supuestos operativos de 02")
        assumptions = pd.DataFrame({"supuesto": features.get("critical_assumptions", [])})
        st.dataframe(assumptions, use_container_width=True, hide_index=True, height=180)

    st.markdown("")
    bottom_left, bottom_divider, bottom_right = st.columns([1.0, 0.06, 1.0])
    with bottom_left:
        st.markdown("### Variables Nuevas Creadas en 02")
        st.caption("Estas columnas no existían como tal en el dato raw; se construyen para entrenamiento y scoring.")
        st.dataframe(
            derived_df[["column", "reason"]],
            use_container_width=True,
            hide_index=True,
            height=520,
        )
    with bottom_divider:
        st.markdown('<div class="split-note"></div>', unsafe_allow_html=True)
    with bottom_right:
        st.markdown("### Variables Excluidas del Entrenamiento")
        st.caption("Aquí se ve la poda final del set de variables antes de entrenar el modelo.")
        st.dataframe(
            excluded_df[["column", "reason"]],
            use_container_width=True,
            hide_index=True,
            height=520,
        )


def render_model_tab(training: dict, evaluation: dict, survival: dict, explainability: dict) -> None:
    render_section_lead(
        "03 · Modelo",
        "Rendimiento y explicabilidad",
        "El objetivo aquí no es premiar al modelo más vistoso, sino demostrar que el operativo discrimina, calibra y se sostiene en una validación honesta antes de traducirse a decisión económica.",
    )
    holdout = training["holdout_metrics"]
    comparison = survival.get("comparison_vs_current_main_model", {})
    main_business = comparison.get("current_main_business_metrics", {})
    survival_business = comparison.get("survival_holdout_business_metrics", {})
    main_holdout = comparison.get("current_main_holdout_metrics", {})
    survival_holdout = comparison.get("survival_holdout_metrics", {})
    benchmark_name = survival.get("benchmark_name")
    benchmark_label = humanize_model_name(benchmark_name) if benchmark_name else "N/D"
    survival_threshold_label = (
        f"{survival['recommended_threshold']:.3f}" if survival.get("recommended_threshold") is not None else "N/D"
    )
    main_roi_label = f"{main_business['expected_roi']:.2f}" if "expected_roi" in main_business else "N/D"
    survival_roi_label = f"{survival_business['expected_roi']:.2f}" if "expected_roi" in survival_business else "N/D"
    roc_delta = comparison.get("roc_auc_delta")
    if roc_delta is None and "roc_auc" in main_holdout and "roc_auc" in survival_holdout:
        roc_delta = survival_holdout["roc_auc"] - main_holdout["roc_auc"]
    pr_delta = comparison.get("average_precision_delta")
    if pr_delta is None and "average_precision" in main_holdout and "average_precision" in survival_holdout:
        pr_delta = survival_holdout["average_precision"] - main_holdout["average_precision"]
    roc_delta_label = f"{roc_delta:.4f}" if roc_delta is not None else "N/D"
    pr_delta_label = f"{pr_delta:.4f}" if pr_delta is not None else "N/D"
    metric1, metric2, metric3, metric4 = st.columns(4)
    with metric1:
        render_metric_card(
            "Champion ranking",
            humanize_model_name(training["ranking_champion_model"]),
            "La familia que lidera por ranking en validación cruzada.",
            dark=True,
        )
    with metric2:
        render_metric_card(
            "Modelo operativo",
            humanize_model_name(training["best_model_name"]),
            "El que pasa a producción por equilibrio entre ranking y calibración.",
        )
    with metric3:
        render_metric_card(
            "ROC-AUC holdout",
            f"{holdout['roc_auc']:.4f}",
            "Capacidad de separación en la muestra operativa final.",
        )
    with metric4:
        render_metric_card(
            "Brier score",
            f"{holdout['brier_score']:.4f}",
            "Calibración útil para llevar el score a decisión económica.",
            dark=True,
        )

    st.markdown("")
    st.markdown(
        f"""
        <div class="section-card">
            <div class="section-title">Lectura Clave del Modelo</div>
            <ul class="story-list">
                <li><strong>La producción no se la lleva el champion puro:</strong> gana <strong>{humanize_model_name(training["best_model_name"])}</strong> aunque el ranking lo encabece <strong>{humanize_model_name(training["ranking_champion_model"])}</strong>.</li>
                <li><strong>Holdout defendible:</strong> ROC-AUC <strong>{holdout["roc_auc"]:.4f}</strong>, PR-AUC <strong>{holdout["average_precision"]:.4f}</strong> y Brier <strong>{holdout["brier_score"]:.4f}</strong>.</li>
                <li><strong>Validación honesta:</strong> se combina split agrupado por <strong>customer_id</strong> con una cohorte <strong>out-of-time</strong> para vigilar robustez temporal.</li>
                <li><strong>Benchmark descartado:</strong> el survival AFT queda por detrás en señal y en ROI (<strong>{survival_roi_label}</strong> frente a <strong>{main_roi_label}</strong>).</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    benchmark_df = pd.DataFrame(
        [
            {"metrica": "Benchmark comparado", "valor": benchmark_label},
            {"metrica": "Threshold benchmark", "valor": survival_threshold_label},
            {"metrica": "Delta ROC-AUC vs operativo", "valor": roc_delta_label},
            {"metrica": "Delta PR-AUC vs operativo", "valor": pr_delta_label},
            {"metrica": "ROI benchmark vs operativo", "valor": f"{survival_roi_label} vs {main_roi_label}"},
        ]
    )

    st.markdown("")
    top_left, top_right = st.columns([1.0, 1.0])
    with top_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Validación Holdout")
        st.image(str(EVALUATION_DIR / "roc_pr_curves_holdout.png"), use_container_width=True)
        st.markdown(
            f"""
            <div class="caption-note">
                Holdout operativo: ROC-AUC <strong>{holdout['roc_auc']:.4f}</strong>,
                PR-AUC <strong>{holdout['average_precision']:.4f}</strong>. Es la prueba principal de que el modelo separa churners sin perder legibilidad de negocio.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    with top_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Control Temporal")
        cohort_df = load_csv(EVALUATION_TABLE_DIR / "cohort_diagnostics_holdout.csv")
        cohort_df = cohort_df[cohort_df["cohort_type"] == "anio_venta"].copy()
        cohort_df["cohort_value"] = pd.to_numeric(cohort_df["cohort_value"], errors="coerce")
        cohort_df = cohort_df.dropna(
            subset=["cohort_value", "observed_churn_rate", "mean_predicted_probability"]
        ).sort_values("cohort_value")
        if cohort_df.empty:
            st.caption("No hay datos suficientes para mostrar cohortes temporales.")
        else:
            cohort_plot = cohort_df.rename(
                columns={
                    "cohort_value": "Anio de venta",
                    "observed_churn_rate": "Churn observado",
                    "mean_predicted_probability": "Probabilidad predicha",
                }
            )
            render_line_chart(
                cohort_plot,
                "Anio de venta",
                ["Churn observado", "Probabilidad predicha"],
                colors=["#9c4e2e", "#2f6b57"],
                percent_axis=True,
            )
            st.caption(
                "2022 mantiene ROC razonable, pero la tasa base se desploma. El control temporal se usa para vigilar robustez, no para sobre-optimizar el threshold."
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Selección Entre Familias")
    st.markdown(
        f"""
        - El ranking puro deja arriba a **{humanize_model_name(training["ranking_champion_model"])}**, pero la operación se queda con **{humanize_model_name(training["best_model_name"])}**.
        - La razón es pragmática: se tolera no exprimir la última décima de PR-AUC si a cambio se gana mejor calibración y una decisión económica más defendible.
        - La comparación de familias se evalúa con **validación cruzada agrupada** y luego se somete a una **prueba temporal adicional**.
        """
    )
    cv_df = load_csv(TRAINING_DIR / "tables" / "cv_model_comparison.csv").copy()
    cv_view = cv_df[
        ["model_name", "mean_roc_auc", "mean_average_precision", "mean_brier_score", "mean_log_loss"]
    ].head(8)
    cv_view["model_name"] = cv_view["model_name"].map(humanize_model_name)
    cv_view = cv_view.rename(
        columns={
            "model_name": "Modelo",
            "mean_roc_auc": "ROC-AUC",
            "mean_average_precision": "PR-AUC",
            "mean_brier_score": "Brier",
            "mean_log_loss": "Log loss",
        }
    )
    st.dataframe(cv_view, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Benchmark Survival AFT")
    st.dataframe(benchmark_df, use_container_width=True, hide_index=True)
    st.caption("Sirve como contraste metodológico, pero no mejora negocio ni estabilidad frente al pipeline principal.")
    st.markdown("</div>", unsafe_allow_html=True)

    top_groups = pd.DataFrame(explainability.get("top_feature_groups", [])).head(10)
    drivers = pd.DataFrame(explainability.get("directional_drivers", [])).head(12)
    if not drivers.empty:
        drivers["mean_probability"] = drivers["mean_probability"].map(lambda v: fmt_pct(v))
        drivers["risk_delta"] = drivers["risk_delta"].map(lambda v: fmt_pct(v))

    st.markdown("")
    explain_top_left, explain_top_right = st.columns([1.0, 1.0])
    with explain_top_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Explicabilidad Global")
        st.caption("Primero conviene mirar qué bloques pesan más en conjunto antes de bajar al detalle de cada driver.")
        st.image(str(TRAINING_EXPLAIN_DIR / "feature_importance_grouped.png"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with explain_top_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Drivers Direccionales")
        st.caption("Aquí ya no vemos peso agregado, sino señales concretas que empujan el riesgo hacia arriba o hacia abajo.")
        st.image(str(TRAINING_EXPLAIN_DIR / "directional_risk_drivers.png"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    explain_bottom_left, explain_bottom_right = st.columns([1.0, 1.0])
    with explain_bottom_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Grupos con Más Peso")
        st.dataframe(top_groups, use_container_width=True, hide_index=True, height=420)
        st.markdown("</div>", unsafe_allow_html=True)
    with explain_bottom_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Drivers Más Marcados")
        st.dataframe(drivers, use_container_width=True, hide_index=True, height=420)
        st.markdown("</div>", unsafe_allow_html=True)

def render_threshold_tab(evaluation: dict) -> None:
    render_section_lead(
        "04 · Decisión económica",
        "Threshold y validación de negocio",
        "Aquí el score se convierte en una regla operativa. La pregunta no es solo quién parece churner, sino sobre qué base la campaña sigue siendo rentable con falsos positivos aceptables.",
    )
    metric1, metric2, metric3, metric4 = st.columns(4)
    recommended = evaluation["recommended_threshold_strategy"]
    with metric1:
        render_metric_card(
            "Threshold recomendado",
            f"{recommended['threshold']:.3f}",
            "Umbral operativo elegido para bajar falsos positivos y mejorar precisión comercial.",
            dark=True,
        )
    with metric2:
        render_metric_card(
            "Precisión holdout",
            fmt_pct(recommended["holdout_metrics"]["precision"]),
            "Precisión del threshold operativo.",
        )
    with metric3:
        render_metric_card(
            "Recall holdout",
            fmt_pct(recommended["holdout_metrics"]["recall"]),
            "Cobertura del churn real en holdout.",
        )
    with metric4:
        render_metric_card(
            "Share activable",
            fmt_pct(recommended["holdout_metrics"]["campaign_active_share"]),
            "Parte del holdout que entra en campaña con el umbral recomendado.",
        )

    top_left, top_right = st.columns([1.0, 1.0])
    with top_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Trade-off por Threshold")
        st.image(str(EVALUATION_DIR / "threshold_tradeoff_oof.png"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)
    with top_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Thresholds Validados")
        threshold_df = load_csv(EVALUATION_TABLE_DIR / "threshold_validation_holdout.csv").copy()
        threshold_df["precision"] = threshold_df["precision"].map(lambda v: fmt_pct(v))
        threshold_df["recall"] = threshold_df["recall"].map(lambda v: fmt_pct(v))
        threshold_df["expected_incremental_margin_total_eur"] = threshold_df[
            "expected_incremental_margin_total_eur"
        ].map(lambda v: fmt_eur(v))
        threshold_df["expected_roi"] = threshold_df["expected_roi"].map(lambda v: f"{v:.2f}")
        st.dataframe(
            threshold_df[
                [
                    "label",
                    "threshold",
                    "precision",
                    "recall",
                    "expected_incremental_margin_total_eur",
                    "expected_roi",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    bottom_left, bottom_right = st.columns([1.0, 1.0])
    with bottom_left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Matriz de Confusión")
        st.image(str(EVALUATION_DIR / "confusion_matrix_recommended_threshold.png"), use_container_width=True)
        st.markdown(
            """
            <div class="caption-note">
                La política actual endurece el corte respecto a la referencia F1 para reducir falsos positivos y limpiar la base comercial.
                Aun así, el modelo sigue orientado a priorización comercial más que a clasificación estricta: se acepta perder parte del recall a cambio de una base más eficiente.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with bottom_right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Curva de Calibración y Gains")
        st.image(str(EVALUATION_DIR / "calibration_curve_holdout.png"), use_container_width=True)
        st.image(str(EVALUATION_DIR / "lift_gains_holdout.png"), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Conclusiones de Evaluación")
    for item in evaluation.get("key_conclusions", []):
        st.markdown(f"- {item}")
    st.markdown("</div>", unsafe_allow_html=True)


def render_scoring_tab(prediction: dict, validation: dict, strategy: dict, evaluation: dict) -> None:
    render_section_lead(
        "05 · Salida de scoring",
        "Priorización de nuevos clientes",
        "Esta sección enseña la distribución real del score sobre la cohorte nueva y la tabla operativa que usaría negocio para empezar a actuar. La lectura buena es ranking + coherencia económica.",
    )
    segment_df = load_csv(PREDICTION_TABLE_DIR / "segment_summary.csv").copy()
    priority_df = load_csv(PREDICTION_TABLE_DIR / "clientes_prioridad.csv").copy()
    topk_df = load_csv(PREDICTION_VALIDATION_TABLE_DIR / "topk_capture_summary.csv").copy()
    recommended = evaluation["recommended_threshold_strategy"]
    segment_order = {"CRITICO": 0, "ALTO": 1, "MEDIO_ALTO": 2, "BAJO": 3}
    segment_df["segment_sort"] = segment_df["segmento_riesgo"].map(segment_order).fillna(99)
    segment_df = segment_df.sort_values("segment_sort").drop(columns="segment_sort")

    high_risk_clients = segment_df.loc[
        segment_df["segmento_riesgo"].isin(["CRITICO", "ALTO"]), "clientes"
    ].sum()
    high_risk_share = (
        high_risk_clients / prediction["new_clients_scored"] if prediction["new_clients_scored"] else 0.0
    )
    active_share = (
        strategy["campaign_active_clients"] / prediction["new_clients_scored"]
        if prediction["new_clients_scored"]
        else 0.0
    )
    filtered_out = prediction["clients_above_recommended_threshold"] - strategy["campaign_active_clients"]
    agg = validation.get("aggregate_summary", {})
    mean_predicted_probability = agg.get(
        "new_mean_predicted_probability", prediction["mean_predicted_churn_probability"]
    )
    historical_churn_rate = agg.get("historical_mature_churn_rate", 0.0)

    top_10_rows = topk_df.loc[topk_df["top_share"].round(2) == 0.10]
    if top_10_rows.empty and not topk_df.empty:
        top_10_rows = topk_df.head(1)
    top_10_capture = (
        float(top_10_rows.iloc[0]["share_expected_churners"]) if not top_10_rows.empty else 0.0
    )
    maintenance_forecast = prediction.get("maintenance_forecast_model", {})

    metric1, metric2, metric3, metric4 = st.columns(4)
    with metric1:
        render_metric_card(
            "Clientes scoreados",
            fmt_int(prediction["new_clients_scored"]),
            "Cohorte completa procesada con el pipeline validado.",
            dark=True,
        )
    with metric2:
        render_metric_card(
            "Churn esperado",
            fmt_int(round(prediction["expected_churners_sum_probability"])),
            "Suma de probabilidades individuales sobre la cohorte nueva.",
        )
    with metric3:
        render_metric_card(
            "Sobre threshold",
            fmt_int(prediction["clients_above_recommended_threshold"]),
            "Clientes que superan el umbral antes del filtro comercial final.",
        )
    with metric4:
        render_metric_card(
            "Base final",
            fmt_int(strategy["campaign_active_clients"]),
            "Clientes únicos incluidos en el plan comercial actual.",
            dark=True,
        )

    st.markdown(
        f"""
        <div class="summary-grid">
            <div class="story-card story-card-featured">
                <div class="story-card-lead">
                    <div class="section-kicker">Lectura ejecutiva</div>
                    <div class="story-title">Qué dice el scoring y cómo se usa</div>
                    <div class="story-body">
                        El score ya no sirve para validar el modelo, sino para ordenar la cohorte nueva y dejar una base accionable. La salida útil aquí es una priorización
                        comercial que conserva señal de churn, pero solo activa donde la campaña sigue siendo defendible en términos de valor esperado.
                    </div>
                </div>
                <div class="story-inline-grid">
                    <div class="story-inline-stat story-inline-stat-dark">
                        <div class="story-inline-label">Probabilidad media</div>
                        <div class="story-inline-value">{fmt_pct(mean_predicted_probability)}</div>
                        <div class="story-inline-copy">Muy cerca del churn maduro histórico ({fmt_pct(historical_churn_rate)}), señal de una cohorte coherente.</div>
                    </div>
                    <div class="story-inline-stat">
                        <div class="story-inline-label">Captura top 10%</div>
                        <div class="story-inline-value">{fmt_pct(top_10_capture)}</div>
                        <div class="story-inline-copy">El primer decil del ranking concentra una parte desproporcionada del churn esperado.</div>
                    </div>
                    <div class="story-inline-stat">
                        <div class="story-inline-label">Base final</div>
                        <div class="story-inline-value">{fmt_int(strategy["campaign_active_clients"])}</div>
                        <div class="story-inline-copy">Representa el {fmt_pct(active_share)} de la cohorte nueva incluida en el journey comercial actual.</div>
                    </div>
                </div>
                <div class="insight-note">
                    La fricción operativa no está en generar score, sino en pasar de {fmt_int(prediction["clients_above_recommended_threshold"])} clientes sobre threshold a
                    una base final de {fmt_int(strategy["campaign_active_clients"])} con sentido comercial.
                </div>
            </div>
            <div class="story-card">
                <div class="section-kicker">Dónde está el riesgo</div>
                <div class="story-title">La señal se concentra arriba</div>
                <div class="story-value">{fmt_int(high_risk_clients)} clientes en CRITICO + ALTO</div>
                <ul class="story-list">
                    <li>Suponen el {fmt_pct(high_risk_share)} de la cohorte total.</li>
                    <li>Ahí se concentra el grueso del riesgo y la mayor parte de la presión comercial.</li>
                    <li>Los segmentos por debajo del threshold no se activan: se conservan como bolsa de observación para futuras cohortes o tests controlados.</li>
                </ul>
            </div>
            <div class="story-card story-card-accent">
                <div class="section-kicker">Lectura operativa</div>
                <div class="story-title">Qué queda fuera y por qué</div>
                <ul class="story-list">
                    <li><strong>Sobre threshold:</strong> {fmt_int(prediction["clients_above_recommended_threshold"])} clientes entran en el radar inicial.</li>
                    <li><strong>Filtrado final:</strong> {fmt_int(filtered_out)} se caen antes de campaña porque no compensan por valor esperado.</li>
                    <li><strong>Salida útil:</strong> la tabla de prioridad ya llega ordenada para ejecución, no solo para análisis.</li>
                </ul>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Segmentación de nuevos clientes")
    seg_left, seg_right = st.columns([1.05, 0.95])
    with seg_left:
        render_segment_distribution_chart(segment_df)
    with seg_right:
        segment_view = segment_df.rename(
            columns={
                "segmento_riesgo": "Segmento",
                "clientes": "Clientes",
                "share_clientes": "Share",
                "probabilidad_media": "Prob. media",
                "pvp_medio": "PVP medio",
                "margen_neto_medio": "Margen neto medio",
            }
        ).copy()
        segment_view["Clientes"] = segment_view["Clientes"].map(lambda v: fmt_int(v))
        segment_view["Share"] = segment_view["Share"].map(lambda v: fmt_pct(v))
        segment_view["Prob. media"] = segment_view["Prob. media"].map(lambda v: fmt_pct(v))
        segment_view["PVP medio"] = segment_view["PVP medio"].map(lambda v: fmt_eur(v, 0))
        segment_view["Margen neto medio"] = segment_view["Margen neto medio"].map(lambda v: fmt_eur(v, 0))
        st.dataframe(segment_view, use_container_width=True, hide_index=True)
    st.caption(
        "La segmentación enseña cómo cae la cohorte nueva por nivel de riesgo antes del filtro comercial final. "
        "CRITICO y ALTO concentran la señal de churn. La activación final solo admite clientes por encima del threshold y deja BAJO como bolsa de seguimiento, no de campaña."
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if maintenance_forecast:
        retention_model = maintenance_forecast.get("retention_any_revision_model", {})
        st.markdown("")
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Señal predictiva de vuelta a postventa")
        rt1, rt2, rt3 = st.columns(3)
        with rt1:
            render_metric_card(
                "Filas validadas",
                fmt_int(retention_model.get("validation_rows", maintenance_forecast.get("training_rows", 0))),
                "Clientes históricos maduros usados para entrenar y validar la señal de vuelve / no vuelve.",
                dark=True,
            )
        with rt2:
            render_metric_card(
                "Share que vuelve",
                fmt_pct(retention_model.get("positive_rate", 0.0)),
                "Peso histórico de clientes con al menos una revisión en el horizonte observado.",
            )
        with rt3:
            render_metric_card(
                "Qué predice",
                "Vuelve / no vuelve",
                "Es una señal binaria de retorno a postventa, no una estimación causal del efecto de la campaña.",
            )

        st.markdown(
            """
            <div class="caption-note">
                <strong>Qué papel juega esta pieza.</strong> Aquí solo se construye una señal predictiva sencilla para detectar qué perfiles se parecen a clientes que sí vuelven a postventa.
                La app la usa como apoyo para valorar potencial postventa, no como argumento central de negocio.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            - No dice cuántas revisiones provocará una campaña.
            - Sí ayuda a separar perfiles con más o menos probabilidad de volver al taller alguna vez.
            - La lógica comercial y el ROI siguen siendo una capa de negocio construida encima de esta señal.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("")
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Calidad del forecast de revisiones")
        mf1, mf2, mf3, mf4 = st.columns(4)
        with mf1:
            render_metric_card(
                "Filas maduras",
                fmt_int(maintenance_forecast.get("training_rows", 0)),
                "Clientes históricos con 5 años de seguimiento usados para validar N.",
                dark=True,
            )
        with mf2:
            render_metric_card(
                "MAE revisiones",
                f"{maintenance_forecast.get('mae_revisions', 0.0):.2f}",
                "Error absoluto medio al estimar el número de revisiones futuras.",
            )
        with mf3:
            render_metric_card(
                "Acierto ±1 revisión",
                fmt_pct(maintenance_forecast.get("within_one_revision_rate", 0.0)),
                "Porcentaje de clientes donde el forecast cae a una revisión de distancia o menos.",
            )
        with mf4:
            render_metric_card(
                "Acierto exacto",
                fmt_pct(maintenance_forecast.get("exact_accuracy", 0.0)),
                "Acierto exacto del conteo discreto de revisiones futuras.",
            )

        st.markdown(
            """
            <div class="caption-note">
                <strong>Lectura correcta.</strong> Esto valida el forecast de revisiones futuras `N`, no la efectividad de la campaña.
                El modelo sí tiene evidencia para estimar potencial postventa de forma operativa; lo que no tiene es un histórico experimental
                para aprender causalmente si un email, un WhatsApp o un descuento consiguen una revisión adicional.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            - Lo defendible con datos es: `N` sirve para ranking y para valorar potencial postventa.
            - Lo no defendible como predicción aprendida es: “la campaña hará que este cliente se quede exactamente una revisión más”.
            - Por eso el ROI se debe leer como escenario económico esperado, no como una predicción causal validada de retención.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    top1, top2 = st.columns([1.0, 1.0])
    with top1:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Distribución de Probabilidades")
        st.image(str(PREDICTION_DIR / "probability_distribution_new_clients.png"), use_container_width=True)
        st.caption(
            f"Media predicha: {fmt_pct(prediction['mean_predicted_churn_probability'])} | "
            f"mediana: {fmt_pct(prediction['median_predicted_churn_probability'])}"
        )
        st.markdown(
            f"""
            <div class="insight-note">
                <strong>Cómo leer esta forma:</strong> que la distribución no parezca un “camello” perfecto no es un problema en sí mismo.
                Una doble joroba muy limpia exigiría una separación casi perfecta entre churners y no churners, o dos subpoblaciones
                extremadamente distintas. Aquí sigue existiendo solape entre perfiles de riesgo, que es lo normal en un problema real y calibrado.
                Por eso la forma esperable es un pico
                fuerte en probabilidades bajas y una masa amplia en la zona media-alta, no necesariamente dos jorobas nítidas.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with top2:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### CLTV vs Riesgo")
        st.image(str(PREDICTION_DIR / "cltv_vs_risk_segment.png"), use_container_width=True)
        st.caption("Cruza propensión de churn y valor potencial para evitar que la activación se quede en una lectura puramente probabilística.")
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Clientes Prioritarios")
    tienda_options = ["Todas"] + sorted(priority_df["tienda_desc"].dropna().astype(str).unique().tolist())
    segment_options = ["Todos"] + sorted(priority_df["segmento_riesgo"].dropna().astype(str).unique().tolist())
    filter_col1, filter_col2, filter_col3 = st.columns(3)
    with filter_col1:
        tienda_filter = st.selectbox("Tienda", tienda_options, key="tienda_filter")
    with filter_col2:
        segment_filter = st.selectbox("Segmento", segment_options, key="segment_filter")
    with filter_col3:
        limit = st.slider("Filas", 10, 100, 20, 10, key="priority_limit")

    filtered = priority_df.copy()
    if tienda_filter != "Todas":
        filtered = filtered[filtered["tienda_desc"].astype(str) == tienda_filter]
    if segment_filter != "Todos":
        filtered = filtered[filtered["segmento_riesgo"].astype(str) == segment_filter]

    filtered = filtered.sort_values("churn_probability", ascending=False).head(limit)
    if "revisiones_futuras_esperadas" in filtered.columns:
        filtered["revisiones_futuras_esperadas"] = filtered["revisiones_futuras_esperadas"].map(
            lambda v: f"{float(v):.1f}" if pd.notna(v) else "N/D"
        )
    if "revisiones_futuras_probables" in filtered.columns:
        filtered["revisiones_futuras_probables"] = filtered["revisiones_futuras_probables"].map(
            lambda v: f"{int(v)}" if pd.notna(v) else "N/D"
        )
    if "any_revision_probability" in filtered.columns:
        filtered["any_revision_probability"] = filtered["any_revision_probability"].map(lambda v: fmt_pct(v))
    filtered["churn_probability"] = filtered["churn_probability"].map(lambda v: fmt_pct(v))
    filtered["applied_threshold"] = filtered["applied_threshold"].map(lambda v: f"{v:.3f}")
    priority_columns = [
        "ranking_global",
        "registro_id",
        "segmento_riesgo",
        "churn_probability",
        "any_revision_probability",
        "revisiones_futuras_esperadas",
        "revisiones_futuras_probables",
        "perfil_revision_futura",
        "applied_threshold",
        "tienda_desc",
        "accion_recomendada",
    ]
    priority_columns = [column for column in priority_columns if column in filtered.columns]
    st.dataframe(filtered[priority_columns], use_container_width=True, hide_index=True)
    st.caption(
        "La tabla se ordena por probabilidad de churn y ahora añade dos lecturas de postventa: la probabilidad de volver al menos una vez y la estimación de revisiones futuras. "
        "Así se ve a la vez qué clientes entran en radar comercial y qué trayectoria postventa cabe esperar."
    )
    with st.expander("Cómo interpretar la estimación de revisiones futuras"):
        st.markdown(
            """
            - La estimación sale de un forecast híbrido: combina aprendizaje sobre clientes históricos maduros con reglas de coherencia por churn.
            - `Revisiones futuras esperadas` es una expectativa continua y sirve mejor para valorar potencial relativo que como número literal.
            - `Revisiones futuras probables` traduce esa expectativa a una lectura operativa más simple (`0`, `1`, `2`, ... `5`).
            - La columna ayuda a priorizar y a estimar CLTV comercial, pero no debe interpretarse como una promesa exacta de cuántas visitas hará ese cliente.
            - En churn alto el modelo limita la cola de revisiones; en churn bajo permite más potencial postventa si el perfil histórico lo respalda.
            """
        )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Validación del Ranking")
    val_left, val_right = st.columns([1.05, 0.95])
    with val_left:
        st.image(str(PREDICTION_VALIDATION_ARTIFACTS_DIR / "aggregate_rate_comparison.png"), use_container_width=True)
    with val_right:
        topk_view = topk_df.head(4).copy()
        topk_view = topk_view.rename(
            columns={
                "top_share": "Top base",
                "clients": "Clientes",
                "mean_probability": "Prob. media",
                "expected_churners": "Churn esperado",
                "share_expected_churners": "Captura churn esperado",
            }
        )
        topk_view["Top base"] = topk_view["Top base"].map(lambda v: fmt_pct(v))
        topk_view["Prob. media"] = topk_view["Prob. media"].map(lambda v: fmt_pct(v))
        topk_view["Churn esperado"] = topk_view["Churn esperado"].map(lambda v: fmt_int(round(v)))
        topk_view["Captura churn esperado"] = topk_view["Captura churn esperado"].map(lambda v: fmt_pct(v))
        st.dataframe(topk_view, use_container_width=True, hide_index=True)
    st.caption(
        "La cohorte nueva mantiene una estructura de riesgo coherente con el histórico, "
        f"con probabilidad media {fmt_pct(mean_predicted_probability)} frente a churn maduro observado {fmt_pct(historical_churn_rate)}. "
        f"Además, el top 10% del ranking captura {fmt_pct(top_10_capture)} del churn esperado."
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render_campaign_tab(strategy: dict) -> None:
    render_section_lead(
        "06 · Activación comercial",
        "Estrategia y capacidad de ejecución",
        "La lógica final no intenta retener al cliente para siempre. Intenta conseguir una revisión adicional rentable. La economía se presenta como escenario esperado de negocio, no como una predicción causal validada de la efectividad de la campaña.",
    )
    roi_with_cltv = (
        strategy["expected_total_value_eur"] / strategy["expected_at_risk_spend_total_eur"]
        if strategy["expected_at_risk_spend_total_eur"] > 0
        else 0.0
    )
    active_cltv_total = strategy.get(
        "active_cltv_total_eur",
        strategy.get("average_active_cltv_eur", 0.0) * strategy.get("campaign_active_clients", 0),
    )
    downside = strategy.get("scenario_sensitivity", {}).get("downside", {})
    downside_value = downside.get("expected_total_value_eur", strategy["expected_total_value_eur"])
    metric1, metric2, metric3, metric4 = st.columns(4)
    with metric1:
        render_metric_card(
            "Campañas activas",
            fmt_int(strategy["campaign_active_clients"]),
            "Clientes únicos que entran en el journey comercial de WhatsApp y email.",
            dark=True,
        )
    with metric2:
        render_metric_card(
            "Margen incremental esperado",
            fmt_eur(strategy["expected_total_value_eur"]),
            f"La cifra actual refleja el margen incremental esperado del plan. CLTV estimado agregado: {fmt_eur(active_cltv_total)}. Downside: {fmt_eur(downside_value)}.",
        )
    with metric3:
        render_metric_card(
            "Clientes / revisiones efectivas",
            f"{fmt_int(round(strategy.get('expected_effective_clients', 0)))} / {strategy.get('expected_effective_revisions', 0):.0f}",
            "Valor esperado de clientes impactados y revisiones adicionales realmente conseguidas.",
        )
    with metric4:
        render_metric_card(
            "ROI marketing / valor total",
            f"{strategy['expected_roi']:.2f} / {roi_with_cltv:.2f}",
            "Primero: ROI sobre marketing incremental. Segundo: valor total esperado sobre gasto total controlable.",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    metric5, metric6, metric7, metric8 = st.columns(4)
    with metric5:
        render_metric_card(
            "CLTV medio activo",
            fmt_eur(strategy.get("average_active_cltv_eur", 0.0), 0),
            "Potencial postventa medio de la base activada.",
            accent=True,
        )
    with metric6:
        render_metric_card(
            "Margen por cliente",
            fmt_eur(strategy.get("expected_margin_per_scored_client_eur", 0.0), 2),
            "Margen incremental esperado por cliente total de la cohorte.",
        )
    with metric7:
        render_metric_card(
            "Gasto total por cliente",
            fmt_eur(strategy.get("expected_total_spend_per_scored_client_eur", 0.0), 2),
            "Marketing más coste esperado de incentivos dividido entre la cohorte.",
        )
    with metric8:
        render_metric_card(
            "Valor por cliente efectivo",
            fmt_eur(strategy.get("expected_value_per_effective_client_eur", 0.0), 2),
            "Cuánto valor esperado deja cada cliente que realmente conseguimos mover hacia una revisión más.",
        )

    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Estrategia en detalle")
    st.markdown(
        f"""
        <div class="caption-note">
            <strong>Objetivo operativo.</strong> {strategy.get("strategy_objective_note", "El objetivo es conseguir una revisión adicional rentable, no retener indefinidamente al cliente.")}
        </div>
        """,
        unsafe_allow_html=True,
    )
    for item in strategy.get("strategy_detail", []):
        st.markdown(
            f'<div style="margin: 0.28rem 0 0.28rem 0;">• {highlight_strategy_text(item)}</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        """
        <div class="caption-note">
            <strong>Lectura económica del canal.</strong> WhatsApp y email se mantienen porque son acciones muy baratas, así que aunque parte de la base no responda el coste sigue siendo bajo.
            El descuento no consume presupuesto por adelantado: solo se convierte en coste si el cliente acepta la oferta y vuelve a taller.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "La lectura correcta del plan es incremental: se busca empujar una visita más a taller cuando el valor esperado compensa el contacto y el incentivo."
    )
    st.markdown(
        """
        <div class="caption-note">
            <strong>Limitación importante.</strong> La parte comercial no está validada como uplift causal porque no existe un histórico de campañas reales con grupo control.
            Por eso aquí hablamos de escenario esperado y no de predicción demostrada de retención.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    active_clients_df = load_csv(STRATEGY_TABLE_DIR / "clientes_campana.csv").copy()

    n_summary_df = load_csv(STRATEGY_TABLE_DIR / "n_vs_churn_cltv_summary.csv").copy()
    if not n_summary_df.empty:
        st.markdown("")
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### N predicha vs churn y CLTV")
        n_summary_df["n_mantenimientos_predicho"] = pd.to_numeric(
            n_summary_df["n_mantenimientos_predicho"], errors="coerce"
        )
        n_summary_df["clientes"] = pd.to_numeric(n_summary_df["clientes"], errors="coerce")
        n_summary_df["churn_medio_predicho"] = pd.to_numeric(
            n_summary_df["churn_medio_predicho"], errors="coerce"
        )
        n_summary_df["cltv_medio"] = pd.to_numeric(n_summary_df["cltv_medio"], errors="coerce")
        n_summary_df["clientes_activos"] = pd.to_numeric(n_summary_df["clientes_activos"], errors="coerce")
        n_summary_df["share_activa"] = pd.to_numeric(n_summary_df["share_activa"], errors="coerce")
        n_summary_df["margen_incremental_total"] = pd.to_numeric(
            n_summary_df["margen_incremental_total"], errors="coerce"
        )
        n_summary_df["valor_total_esperado"] = pd.to_numeric(
            n_summary_df["valor_total_esperado"], errors="coerce"
        )
        n_summary_df["roi_marketing"] = pd.to_numeric(n_summary_df["roi_marketing"], errors="coerce")
        n_summary_df["elegibles_segundo_vehiculo"] = pd.to_numeric(
            n_summary_df["elegibles_segundo_vehiculo"], errors="coerce"
        )
        n_view = n_summary_df.rename(
            columns={
                "n_mantenimientos_predicho": "N predicha",
                "clientes": "Clientes",
                "churn_medio_predicho": "Churn medio",
                "cltv_medio": "CLTV medio",
                "clientes_activos": "Clientes activos",
                "share_activa": "Share activa",
                "margen_incremental_total": "Margen incremental",
                "valor_total_esperado": "Valor total",
                "roi_marketing": "ROI marketing",
                "elegibles_segundo_vehiculo": "Elegibles 2º vehículo",
            }
        ).copy()
        n_view["N predicha"] = n_view["N predicha"].map(lambda v: f"{int(v)}" if pd.notna(v) else "N/D")
        n_view["Clientes"] = n_view["Clientes"].map(lambda v: fmt_int(v))
        n_view["Churn medio"] = n_view["Churn medio"].map(lambda v: fmt_pct(v))
        n_view["CLTV medio"] = n_view["CLTV medio"].map(lambda v: fmt_eur(v, 0))
        n_view["Clientes activos"] = n_view["Clientes activos"].map(lambda v: fmt_int(v))
        n_view["Share activa"] = n_view["Share activa"].map(lambda v: fmt_pct(v))
        n_view["Margen incremental"] = n_view["Margen incremental"].map(lambda v: fmt_eur(v))
        n_view["Valor total"] = n_view["Valor total"].map(lambda v: fmt_eur(v))
        n_view["ROI marketing"] = n_view["ROI marketing"].map(lambda v: f"{v:.2f}")
        n_view["Elegibles 2º vehículo"] = n_view["Elegibles 2º vehículo"].map(lambda v: fmt_int(v))
        st.dataframe(n_view, use_container_width=True, hide_index=True)
        st.caption(
            "La tabla ordena la nueva lógica: primero se estima N, luego se observa cuánto churn medio, CLTV y margen esperado aparece en cada grupo. "
            "Sirve para comprobar si la trayectoria postventa predicha aporta valor económico aunque no explique por sí sola el riesgo de churn."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    capacity_df = load_csv(STRATEGY_TABLE_DIR / "capacity_scenarios.csv").copy()
    capacity_df["capacity"] = pd.to_numeric(capacity_df["capacity"], errors="coerce")
    capacity_df["expected_total_value_eur"] = pd.to_numeric(capacity_df["expected_total_value_eur"], errors="coerce")
    capacity_df = capacity_df.dropna(subset=["capacity", "expected_total_value_eur"]).sort_values("capacity")

    segment_order = {"CRITICO": 0, "ALTO": 1, "MEDIO_ALTO": 2, "BAJO": 3}
    segment_cltv = (
        active_clients_df.groupby("segmento_riesgo", as_index=False)
        .agg(
            clientes_activos=("registro_id", "count"),
            cltv_medio=("cltv_total_eur", "mean"),
            cltv_total_estimado=("cltv_total_eur", "sum"),
            valor_total=("expected_total_value_eur", "sum"),
        )
        .assign(segment_sort=lambda df: df["segmento_riesgo"].map(segment_order).fillna(99))
        .sort_values("segment_sort")
        .drop(columns="segment_sort")
    )
    top_clients = active_clients_df.sort_values("economic_priority_rank").head(12)

    left, right = st.columns([0.95, 1.05])
    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Margen por Segmento")
        st.image(str(STRATEGY_DIR / "incremental_margin_by_segment.png"), use_container_width=True)
        st.caption(
            "Resume donde se concentra el valor incremental esperado. Si un segmento sale en el playbook pero aqui aparece a cero, "
            "significa que tenia una regla definida pero no supero los filtros finales de rentabilidad."
        )
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Escenarios de Capacidad")
        if capacity_df.empty:
            st.caption("No hay escenarios de capacidad disponibles.")
        else:
            capacity_plot = capacity_df.rename(
                columns={
                    "capacity": "Capacidad comercial",
                    "expected_total_value_eur": "Valor total esperado",
                }
            )
            render_line_chart(
                capacity_plot,
                "Capacidad comercial",
                ["Valor total esperado"],
                colors=["#2f6b57"],
                euro_axis=True,
            )
            show_capacity = capacity_df[
                [
                    "capacity",
                    "selected_clients",
                    "expected_total_value_eur",
                    "expected_roi",
                ]
            ].copy()
            show_capacity = show_capacity.rename(
                columns={
                    "capacity": "Capacidad",
                    "selected_clients": "Clientes activados",
                    "expected_total_value_eur": "Valor esperado",
                    "expected_roi": "ROI marketing",
                }
            )
            show_capacity["Valor esperado"] = show_capacity["Valor esperado"].map(lambda v: fmt_eur(v))
            show_capacity["ROI marketing"] = show_capacity["ROI marketing"].map(lambda v: f"{v:.2f}")
            st.dataframe(show_capacity, use_container_width=True, hide_index=True)
        st.caption("Se deja solo la tabla corta de capacidad porque es la que negocio necesita para decidir cuánto volumen puede absorber sin perder rentabilidad.")
        st.markdown("</div>", unsafe_allow_html=True)

    before_marketing_df = load_csv(PREDICTION_TABLE_DIR / "clientes_prioridad.csv").copy()
    if not before_marketing_df.empty:
        scenario_df = before_marketing_df[
            ["registro_id", "customer_id", "segmento_riesgo", "any_revision_probability"]
        ].copy()
        scenario_df["any_revision_probability"] = pd.to_numeric(
            scenario_df["any_revision_probability"], errors="coerce"
        ).fillna(0.0).clip(0.0, 1.0)

        if not active_clients_df.empty and "expected_rescue_probability" in active_clients_df.columns:
            rescue_df = active_clients_df[
                ["registro_id", "customer_id", "expected_rescue_probability"]
            ].copy()
            rescue_df["expected_rescue_probability"] = pd.to_numeric(
                rescue_df["expected_rescue_probability"], errors="coerce"
            ).fillna(0.0).clip(0.0, 1.0)
            scenario_df = scenario_df.merge(
                rescue_df,
                on=["registro_id", "customer_id"],
                how="left",
                validate="one_to_one",
            )
        else:
            scenario_df["expected_rescue_probability"] = 0.0

        scenario_df["expected_rescue_probability"] = scenario_df["expected_rescue_probability"].fillna(0.0)
        scenario_df["prob_vuelve_antes_marketing"] = scenario_df["any_revision_probability"]
        scenario_df["prob_vuelve_con_marketing"] = (
            scenario_df["prob_vuelve_antes_marketing"] + scenario_df["expected_rescue_probability"]
        ).clip(0.0, 1.0)
        scenario_df["clientes_esperados_antes_marketing"] = scenario_df["prob_vuelve_antes_marketing"]
        scenario_df["clientes_esperados_con_marketing"] = scenario_df["prob_vuelve_con_marketing"]

        before_after_summary = (
            scenario_df.groupby("segmento_riesgo", as_index=False)
            .agg(
                clientes=("registro_id", "count"),
                clientes_esperados_antes_marketing=("clientes_esperados_antes_marketing", "sum"),
                clientes_esperados_con_marketing=("clientes_esperados_con_marketing", "sum"),
            )
        )
        segment_order = {"CRITICO": 0, "ALTO": 1, "MEDIO_ALTO": 2, "BAJO": 3, "VIGILANCIA": 4}
        before_after_summary["segment_sort"] = before_after_summary["segmento_riesgo"].map(segment_order).fillna(99)
        before_after_summary = before_after_summary.sort_values("segment_sort").drop(columns="segment_sort")
        before_after_summary["uplift_clientes_esperados"] = (
            before_after_summary["clientes_esperados_con_marketing"]
            - before_after_summary["clientes_esperados_antes_marketing"]
        )

        total_before = float(before_after_summary["clientes_esperados_antes_marketing"].sum())
        total_after = float(before_after_summary["clientes_esperados_con_marketing"].sum())

        st.markdown("")
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Antes del marketing vs escenario con marketing")
        churn_left, churn_right = st.columns([1.1, 0.9])
        with churn_left:
            before_after_values = before_after_summary[
                ["clientes_esperados_antes_marketing", "clientes_esperados_con_marketing"]
            ].to_numpy(dtype=float)
            y_min = float(before_after_values.min())
            y_max = float(before_after_values.max())
            y_span = max(y_max - y_min, 1.0)
            zoom_padding = max(y_span * 0.10, 4.0)
            uplift_annotation_y = y_max + zoom_padding * 0.22
            uplift_annotations = [
                (idx, uplift_annotation_y, f"+{int(round(row.uplift_clientes_esperados))}", "#166534")
                for idx, row in enumerate(before_after_summary.itertuples(index=False))
            ]
            before_after_chart = before_after_summary.rename(
                columns={
                    "segmento_riesgo": "Segmento",
                    "clientes_esperados_antes_marketing": "Antes del marketing",
                    "clientes_esperados_con_marketing": "Escenario con marketing",
                }
            )
            render_line_chart(
                before_after_chart,
                "Segmento",
                ["Antes del marketing", "Escenario con marketing"],
                colors=["#b45309", "#166534"],
                y_limits=(max(0.0, y_min - zoom_padding), y_max + zoom_padding),
                figure_size=(8.8, 4.6),
                point_annotations=uplift_annotations,
                legend_loc="upper left",
                legend_bbox_to_anchor=(0.0, 0.93),
            )
        with churn_right:
            before_after_view = before_after_summary.rename(
                columns={
                    "segmento_riesgo": "Segmento",
                    "clientes": "Clientes",
                    "clientes_esperados_antes_marketing": "Esperados antes marketing",
                    "clientes_esperados_con_marketing": "Esperados con marketing",
                    "uplift_clientes_esperados": "Uplift esperado",
                }
            ).copy()
            before_after_view["Clientes"] = before_after_view["Clientes"].map(lambda v: fmt_int(v))
            before_after_view["Esperados antes marketing"] = before_after_view["Esperados antes marketing"].map(
                lambda v: fmt_int(round(v))
            )
            before_after_view["Esperados con marketing"] = before_after_view["Esperados con marketing"].map(
                lambda v: fmt_int(round(v))
            )
            before_after_view["Uplift esperado"] = before_after_view["Uplift esperado"].map(
                lambda v: fmt_int(round(v))
            )
            st.dataframe(
                before_after_view[
                    ["Segmento", "Clientes", "Esperados antes marketing", "Esperados con marketing", "Uplift esperado"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        st.caption(
            f"Antes del marketing, el modelo real estima unos {fmt_int(round(total_before))} clientes que volverían al menos una vez. "
            f"Con la estrategia, el escenario de negocio sube esa cifra a {fmt_int(round(total_after))}. "
            "La línea marrón sí sale del predictor aprendido; la verde añade la probabilidad de rescate del escenario comercial."
        )
        st.markdown(
            """
            <div class="caption-note">
                <strong>Cómo leer este vs.</strong> El “antes” sale de `any_revision_probability`, el clasificador real de vuelve/no vuelve. El “después” no es una predicción aprendida nueva:
                es un escenario que suma la probabilidad de rescate atribuida a marketing y la recorta a 100% por cliente para no pasarnos.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### CLTV por segmento activado")
    cltv_left, cltv_right = st.columns([1.0, 1.0])
    with cltv_left:
        cltv_chart = segment_cltv.rename(
            columns={
                "segmento_riesgo": "Segmento",
                "cltv_medio": "CLTV medio",
            }
        )
        render_line_chart(
            cltv_chart,
            "Segmento",
            ["CLTV medio"],
            colors=["#8b6f47"],
            euro_axis=True,
        )
    with cltv_right:
        cltv_view = segment_cltv.rename(
            columns={
                "segmento_riesgo": "Segmento",
                "clientes_activos": "Clientes activos",
                "cltv_medio": "CLTV medio",
                "cltv_total_estimado": "CLTV estimado",
                "valor_total": "Valor total",
            }
        ).copy()
        cltv_view["CLTV medio"] = cltv_view["CLTV medio"].map(lambda v: fmt_eur(v, 0))
        cltv_view["CLTV estimado"] = cltv_view["CLTV estimado"].map(lambda v: fmt_eur(v))
        cltv_view["Valor total"] = cltv_view["Valor total"].map(lambda v: fmt_eur(v))
        st.dataframe(cltv_view, use_container_width=True, hide_index=True)
    st.caption("Aquí sí merece aparecer CLTV estimado: explica por qué segmentos con menos volumen pueden seguir siendo prioritarios por valor potencial de cliente, aunque el plan económico actual se esté leyendo sobre margen incremental esperado.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Top clientes por prioridad económica")
    top_clients["churn_probability"] = top_clients["churn_probability"].map(lambda v: fmt_pct(v))
    top_clients["expected_incremental_margin_eur"] = top_clients["expected_incremental_margin_eur"].map(
        lambda v: fmt_eur(v, 2)
    )
    top_clients["cltv_total_eur"] = top_clients["cltv_total_eur"].map(
        lambda v: fmt_eur(v, 2)
    )
    top_clients["expected_total_value_eur"] = top_clients["expected_total_value_eur"].map(
        lambda v: fmt_eur(v, 2)
    )
    st.dataframe(
        top_clients[
            [
                "economic_priority_rank",
                "registro_id",
                "segmento_riesgo",
                "campaign_name",
                "churn_probability",
                "expected_incremental_margin_eur",
                "cltv_total_eur",
                "expected_total_value_eur",
                "tienda_desc",
            ]
        ].rename(
            columns={
                "economic_priority_rank": "Ranking",
                "registro_id": "Registro",
                "segmento_riesgo": "Segmento",
                "campaign_name": "Campaña",
                "churn_probability": "Prob. churn",
                "expected_incremental_margin_eur": "Margen incremental",
                "cltv_total_eur": "CLTV estimado",
                "expected_total_value_eur": "Valor total",
                "tienda_desc": "Tienda",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption("Se reduce la tabla al ranking económico real para que la lectura priorice a quién activar y cuánto valor esperado aporta cada caso.")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Clientes activados por campaña")
    st.image(str(STRATEGY_DIR / "campaign_clients_activated.png"), use_container_width=True)
    st.caption(
        f"Gasto controlable total: {fmt_eur(strategy['expected_at_risk_spend_total_eur'])} | "
        f"CLTV agregado estimado: {fmt_eur(active_cltv_total)}."
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render_simulation_tab(strategy: dict) -> None:
    render_section_lead(
        "07 · Simulación",
        "Sandbox de estrategia comercial",
        "Esta pestaña no reentrena modelos. Sirve para tensionar la estrategia actual y ver qué pasa si cambias capacidad, umbral y presión comercial antes de llevar la decisión a negocio.",
    )
    simulation_df = load_csv(STRATEGY_TABLE_DIR / "clientes_campana.csv").copy()
    if simulation_df.empty:
        st.info("No hay base de campaña disponible para construir el simulador.")
        return

    numeric_columns = [
        "churn_probability",
        "economic_priority_rank",
        "expected_incremental_margin_eur",
        "cltv_total_eur",
        "expected_action_cost_eur",
        "coste_marketing",
        "expected_campaign_effective_revisions",
        "expected_clients_effective_probability",
        "expected_rescue_probability",
    ]
    for column in numeric_columns:
        if column in simulation_df.columns:
            simulation_df[column] = pd.to_numeric(simulation_df[column], errors="coerce").fillna(0.0)

    simulation_df = simulation_df.sort_values("economic_priority_rank").copy()
    segment_options = sorted(simulation_df["segmento_riesgo"].dropna().astype(str).unique().tolist())
    default_segments = [segment for segment in ["CRITICO", "ALTO", "MEDIO_ALTO", "BAJO"] if segment in segment_options]
    if not default_segments:
        default_segments = segment_options

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Palancas del simulador")
    ctl1, ctl2, ctl3 = st.columns(3)
    with ctl1:
        selected_segments = st.multiselect(
            "Segmentos incluidos",
            options=segment_options,
            default=default_segments,
            key="sim_segments",
        )
    with ctl2:
        threshold = st.slider(
            "Threshold mínimo de churn",
            min_value=0.00,
            max_value=0.45,
            value=float(strategy.get("recommended_threshold", 0.20)),
            step=0.01,
            key="sim_threshold",
        )
    with ctl3:
        max_capacity = int(len(simulation_df))
        default_capacity = min(max_capacity, 3000)
        capacity = st.slider(
            "Capacidad comercial",
            min_value=250,
            max_value=max_capacity,
            value=default_capacity,
            step=250,
            key="sim_capacity",
        )

    ctl4, ctl5, ctl6 = st.columns(3)
    with ctl4:
        effectiveness_multiplier = st.slider(
            "Efectividad comercial",
            min_value=0.60,
            max_value=1.40,
            value=1.00,
            step=0.05,
            key="sim_effectiveness",
        )
    with ctl5:
        marketing_multiplier = st.slider(
            "Presión de marketing",
            min_value=0.60,
            max_value=1.40,
            value=1.00,
            step=0.05,
            key="sim_marketing_pressure",
        )
    with ctl6:
        incentive_multiplier = st.slider(
            "Intensidad de incentivo",
            min_value=0.60,
            max_value=1.40,
            value=1.00,
            step=0.05,
            key="sim_incentive_pressure",
        )
    st.caption(
        "Lectura correcta: el modelo de churn y el forecast de postventa no cambian. Lo que cambia aquí es el escenario comercial que construimos encima."
    )
    st.markdown("</div>", unsafe_allow_html=True)

    filtered_df = simulation_df.copy()
    if selected_segments:
        filtered_df = filtered_df[filtered_df["segmento_riesgo"].astype(str).isin(selected_segments)]
    filtered_df = filtered_df[filtered_df["churn_probability"] >= threshold].copy()
    filtered_df = filtered_df.sort_values("economic_priority_rank").head(capacity)

    if filtered_df.empty:
        st.warning("Con la combinación actual de segmentos, threshold y capacidad no queda ningún cliente en el sandbox.")
        return

    selected_clients = int(len(filtered_df))
    base_value = float(filtered_df["expected_incremental_margin_eur"].sum())
    base_marketing_spend = float(filtered_df["coste_marketing"].sum())
    base_action_spend = float(filtered_df["expected_action_cost_eur"].sum())
    simulated_value = base_value * effectiveness_multiplier
    simulated_marketing_spend = base_marketing_spend * marketing_multiplier
    simulated_action_spend = base_action_spend * incentive_multiplier
    simulated_total_spend = simulated_marketing_spend + simulated_action_spend
    simulated_effective_clients = min(
        float(selected_clients),
        float(filtered_df["expected_clients_effective_probability"].sum()) * effectiveness_multiplier,
    )
    simulated_effective_revisions = (
        float(filtered_df["expected_campaign_effective_revisions"].sum()) * effectiveness_multiplier
    )
    simulated_rescued_clients = min(
        float(selected_clients),
        float(filtered_df["expected_rescue_probability"].sum()) * effectiveness_multiplier,
    )
    simulated_roi_marketing = (
        simulated_value / simulated_marketing_spend if simulated_marketing_spend > 0 else 0.0
    )
    simulated_roi_total = simulated_value / simulated_total_spend if simulated_total_spend > 0 else 0.0

    metric1, metric2, metric3, metric4 = st.columns(4)
    with metric1:
        render_metric_card(
            "Clientes simulados",
            fmt_int(selected_clients),
            "Base que queda tras aplicar segmentos, threshold y límite de capacidad.",
            dark=True,
        )
    with metric2:
        render_metric_card(
            "Valor esperado",
            fmt_eur(simulated_value),
            "Margen esperado bajo el escenario ajustado por la efectividad comercial.",
            accent=True,
        )
    with metric3:
        render_metric_card(
            "ROI marketing / total",
            f"{simulated_roi_marketing:.2f} / {simulated_roi_total:.2f}",
            "Primero sobre marketing puro. Segundo sobre marketing + incentivo.",
        )
    with metric4:
        render_metric_card(
            "Clientes / revisiones",
            f"{fmt_int(round(simulated_effective_clients))} / {simulated_effective_revisions:.0f}",
            "Clientes efectivos y revisiones efectivas esperadas dentro del sandbox.",
        )

    metric5, metric6, metric7, metric8 = st.columns(4)
    with metric5:
        render_metric_card(
            "Rescatados esperados",
            fmt_int(round(simulated_rescued_clients)),
            "Clientes que el escenario comercial empujaría a volver al menos una vez.",
        )
    with metric6:
        render_metric_card(
            "Gasto marketing",
            fmt_eur(simulated_marketing_spend),
            "Coste de contacto tras aplicar la presión comercial elegida.",
        )
    with metric7:
        render_metric_card(
            "Gasto incentivo",
            fmt_eur(simulated_action_spend),
            "Coste esperado de descuentos y acciones tras el multiplicador de incentivo.",
        )
    with metric8:
        render_metric_card(
            "Delta vs plan base",
            fmt_eur(simulated_value - float(strategy.get("expected_total_value_eur", 0.0))),
            "Diferencia contra el escenario base que ahora mismo enseña la pestaña 06.",
        )

    segment_simulation = (
        filtered_df.groupby("segmento_riesgo", as_index=False)
        .agg(
            clientes=("registro_id", "count"),
            valor_base=("expected_incremental_margin_eur", "sum"),
            marketing_base=("coste_marketing", "sum"),
            incentivo_base=("expected_action_cost_eur", "sum"),
            rescatados_base=("expected_rescue_probability", "sum"),
            revisiones_base=("expected_campaign_effective_revisions", "sum"),
        )
    )
    if not segment_simulation.empty:
        segment_order = {"CRITICO": 0, "ALTO": 1, "MEDIO_ALTO": 2, "BAJO": 3, "VIGILANCIA": 4}
        segment_simulation["segment_sort"] = segment_simulation["segmento_riesgo"].map(segment_order).fillna(99)
        segment_simulation = segment_simulation.sort_values("segment_sort").drop(columns="segment_sort")
        segment_simulation["valor_simulado"] = segment_simulation["valor_base"] * effectiveness_multiplier
        segment_simulation["marketing_simulado"] = segment_simulation["marketing_base"] * marketing_multiplier
        segment_simulation["incentivo_simulado"] = segment_simulation["incentivo_base"] * incentive_multiplier
        segment_simulation["rescatados_simulados"] = (
            segment_simulation["rescatados_base"] * effectiveness_multiplier
        ).clip(lower=0.0)
        segment_simulation["revisiones_simuladas"] = (
            segment_simulation["revisiones_base"] * effectiveness_multiplier
        ).clip(lower=0.0)
        segment_simulation["roi_total_simulado"] = segment_simulation["valor_simulado"].div(
            segment_simulation["marketing_simulado"] + segment_simulation["incentivo_simulado"]
        ).fillna(0.0)

        st.markdown("")
        seg_left, seg_right = st.columns([1.05, 0.95])
        with seg_left:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown("### Valor simulado por segmento")
            simulation_chart = segment_simulation.rename(
                columns={
                    "segmento_riesgo": "Segmento",
                    "valor_simulado": "Valor simulado",
                }
            )
            render_line_chart(
                simulation_chart,
                "Segmento",
                ["Valor simulado"],
                colors=["#2f6b57"],
                euro_axis=True,
                figure_size=(8.8, 4.0),
            )
            st.caption(
                "Sirve para ver rápido dónde se concentra el valor si endureces el threshold o recortas la capacidad."
            )
            st.markdown("</div>", unsafe_allow_html=True)
        with seg_right:
            st.markdown('<div class="section-card">', unsafe_allow_html=True)
            st.markdown("### Resumen del escenario")
            segment_view = segment_simulation.rename(
                columns={
                    "segmento_riesgo": "Segmento",
                    "clientes": "Clientes",
                    "valor_simulado": "Valor simulado",
                    "rescatados_simulados": "Rescatados",
                    "revisiones_simuladas": "Revisiones",
                    "roi_total_simulado": "ROI total",
                }
            ).copy()
            segment_view["Clientes"] = segment_view["Clientes"].map(lambda v: fmt_int(v))
            segment_view["Valor simulado"] = segment_view["Valor simulado"].map(lambda v: fmt_eur(v))
            segment_view["Rescatados"] = segment_view["Rescatados"].map(lambda v: fmt_int(round(v)))
            segment_view["Revisiones"] = segment_view["Revisiones"].map(lambda v: fmt_int(round(v)))
            segment_view["ROI total"] = segment_view["ROI total"].map(lambda v: f"{v:.2f}")
            st.dataframe(
                segment_view[["Segmento", "Clientes", "Valor simulado", "Rescatados", "Revisiones", "ROI total"]],
                use_container_width=True,
                hide_index=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("")
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown("### Cómo interpretar la simulación")
    st.markdown(
        """
        - `Capacidad comercial` responde a la pregunta: si el equipo solo puede empujar cierto volumen, ¿dónde pongo el corte?
        - `Threshold mínimo` enseña qué pasa si negocio pide una base más agresiva o más conservadora.
        - `Efectividad comercial` no reentrena nada: solo tensiona el uplift del escenario.
        - `Presión de marketing` e `intensidad de incentivo` mueven costes para hacer stress test de la estrategia.
        """
    )
    st.caption(
        "La gracia de esta pestaña es comparar decisiones, no declarar una verdad nueva del modelo. Por eso la llamo sandbox y no predicción."
    )
    st.markdown("</div>", unsafe_allow_html=True)


def render_evidence_tab(
    eda: dict,
    preprocessing: dict,
    features: dict,
    training: dict,
    evaluation: dict,
    prediction: dict,
    strategy: dict,
) -> None:
    render_section_lead(
        "08 · Anexos",
        "Evidencia y entregables",
        "Este apartado concentra las decisiones metodológicas y los archivos descargables. Lo dejo separado para no contaminar la lectura principal de la consola.",
    )
    left, right = st.columns([1.05, 0.95])
    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Decisiones Clave")
        default_open_sections = set()
        sections = [
            ("EDA", eda.get("key_findings", [])),
            ("Preprocessing", preprocessing.get("key_findings", [])),
            ("Feature engineering", features.get("critical_assumptions", [])),
            ("Training", training.get("critical_decisions", [])),
            ("Evaluación", evaluation.get("key_conclusions", [])),
            ("Scoring", prediction.get("key_conclusions", [])),
            ("Estrategia", strategy.get("key_conclusions", [])),
        ]
        for title, items in sections:
            with st.expander(title, expanded=title in default_open_sections):
                for item in items:
                    st.markdown(f"- {item}")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown("### Archivos Principales")
        files = [
            EDA_DIR / "eda_summary.json",
            PREPROCESSING_DIR / "preprocessing_report.json",
            FEATURE_DIR / "feature_manifest.json",
            TRAINING_DIR / "training_summary.json",
            TRAINING_DIR / "survival_aft_summary.json",
            TRAINING_EXPLAIN_DIR / "explainability_summary.json",
            EVALUATION_DIR / "evaluation_summary.json",
            PREDICTION_DIR / "prediction_summary.json",
            PREDICTION_VALIDATION_ARTIFACTS_DIR / "validation_summary.json",
            STRATEGY_DIR / "strategy_summary.json",
            DOCS_BUSINESS_DIR / "resumen_ejecutivo.md",
            DOCS_PRESENTATION_DIR / "guion_presentacion.md",
            DOCS_REFERENCE_DIR / "defensa_threshold_falsos_positivos.md",
        ]
        for file_path in files:
            if file_path.exists():
                with open(file_path, "rb") as handle:
                    st.download_button(
                        label=f"Descargar {file_path.name}",
                        data=handle.read(),
                        file_name=file_path.name,
                        mime="application/octet-stream",
                        use_container_width=True,
                    )
        st.markdown("</div>", unsafe_allow_html=True)


def render_sidebar(training: dict, evaluation: dict, strategy: dict) -> None:
    roi_with_cltv = (
        strategy["expected_total_value_eur"] / strategy["expected_at_risk_spend_total_eur"]
        if strategy["expected_at_risk_spend_total_eur"] > 0
        else 0.0
    )
    with st.sidebar:
        st.markdown("## IA Churn 3")
        st.caption("Consola de evaluación, scoring y activación comercial")
        st.markdown(
            f"""
            <div class="sidebar-panel">
                <div class="section-kicker">Decisión</div>
                <div class="story-title" style="color:#f5efe2;margin-bottom:0.35rem;">Qué hacer ahora</div>
                <div class="aside-copy">
                    Activar una base rentable, no la más grande posible. El score solo se convierte en campaña cuando conserva valor esperado positivo.
                </div>
                <div class="sidebar-kpi-grid">
                    <div class="sidebar-kpi">
                        <div class="sidebar-kpi-label">Modelo</div>
                        <div class="sidebar-kpi-value">{humanize_model_name(training['best_model_name'])}</div>
                    </div>
                    <div class="sidebar-kpi">
                        <div class="sidebar-kpi-label">Threshold</div>
                        <div class="sidebar-kpi-value">{evaluation['recommended_threshold_strategy']['threshold']:.3f}</div>
                    </div>
                    <div class="sidebar-kpi">
                        <div class="sidebar-kpi-label">Campañas</div>
                        <div class="sidebar-kpi-value">{fmt_int(strategy['campaign_active_clients'])}</div>
                    </div>
                    <div class="sidebar-kpi">
                        <div class="sidebar-kpi-label">ROI del plan</div>
                        <div class="sidebar-kpi-value">{roi_with_cltv:.2f}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="sidebar-panel">
                <div class="section-kicker">Guía de lectura</div>
                <ul class="sidebar-list">
                    <li><strong>Primero:</strong> entiende la decisión final y el embudo superior.</li>
                    <li><strong>Después:</strong> valida modelo y threshold para comprobar que la recomendación aguanta.</li>
                    <li><strong>Al final:</strong> baja a scoring, estrategia y anexos si necesitas detalle operativo.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="sidebar-panel">
                <div class="section-kicker">Criterio del caso</div>
                <div class="aside-copy">
                    El threshold operativo se fija deliberadamente para ganar precisión comercial. Después la activación final añade CLTV y rentabilidad para decidir a quién activar y con qué intensidad.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_styles()

    eda = load_json(EDA_DIR / "eda_summary.json")
    preprocessing = load_json(PREPROCESSING_DIR / "preprocessing_report.json")
    features = load_json(FEATURE_DIR / "feature_manifest.json")
    training = load_json(TRAINING_DIR / "training_summary.json")
    survival = load_json(TRAINING_DIR / "survival_aft_summary.json")
    explainability = load_json(TRAINING_EXPLAIN_DIR / "explainability_summary.json")
    evaluation = load_json(EVALUATION_DIR / "evaluation_summary.json")
    prediction = load_json(PREDICTION_DIR / "prediction_summary.json")
    prediction_validation = load_json(PREDICTION_VALIDATION_ARTIFACTS_DIR / "validation_summary.json")
    strategy = load_json(STRATEGY_DIR / "strategy_summary.json")

    render_sidebar(training, evaluation, strategy)
    render_hero(training, evaluation, prediction, strategy)
    st.markdown("")
    render_overview(training, evaluation, prediction, strategy)
    st.markdown("")
    render_process_flow(eda, preprocessing, features, training, evaluation, prediction, strategy)
    st.markdown("")

    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs(
        [
            "00 · Dato raw",
            "01-02 · Contrato",
            "03 · Modelo",
            "04 · Threshold",
            "05 · Scoring",
            "06 · Estrategia",
            "07 · Simulación",
            "08 · Anexos",
        ]
    )

    with tab1:
        render_eda_tab(eda)
    with tab2:
        render_data_prep_tab(preprocessing, features, prediction)
    with tab3:
        render_model_tab(training, evaluation, survival, explainability)
    with tab4:
        render_threshold_tab(evaluation)
    with tab5:
        render_scoring_tab(prediction, prediction_validation, strategy, evaluation)
    with tab6:
        render_campaign_tab(strategy)
    with tab7:
        render_simulation_tab(strategy)
    with tab8:
        render_evidence_tab(eda, preprocessing, features, training, evaluation, prediction, strategy)

    st.markdown(
        """
        <div class="footer-note">
            App construida sobre los artefactos reproducibles del pipeline. Si cambian los CSV o JSON de salida, esta consola refleja automáticamente el nuevo estado del proyecto.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
