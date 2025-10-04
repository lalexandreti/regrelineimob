# -*- coding: utf-8 -*-
# PPCA/UnB — Regressão Imobiliária (Ames) — Space: regrelinemob
# Estrutura com:
# - Bases EN/PT comutáveis (data/ames_en.csv, data/ames_pt.csv)
# - Presets A/B/C (estilo anovaimob) + Reset
# - EDA + Modelagem (OLS, Ridge, Lasso, Robusto) + Diagnóstico (Shapiro, BP, DW)
# - VIF (numéricas) + Coeficientes + Interpretação
# - Header com assets/marker.svg e assets/hero.jpg preservados

import os, math
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gradio as gr
from scipy import stats

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, HuberRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

# =========================
# Caminhos e configurações
# =========================
ASSET_MARKER = "assets/MARCADOR.png"
ASSET_HERO   = "assets/logo_ppca.png"

DATA_EN = "data/ames.csv"
DATA_PT = "data/ames_traduzido.csv"

TARGET_EN = "SalePrice"
TARGET_PT = "PrecoVenda"  # ajuste ao seu CSV traduzido

RANDOM_STATE = 42
NUM_EXEMPLOS = 8  # qtd. de scatter plots automáticos

# =========================
# Mapeamento EN/PT de colunas
# (ajuste aos nomes do seu CSV PT)
# =========================
MAP_EN_PT = {
    "SalePrice": "PrecoVenda",
    "OverallQual": "QualidadeGeral",
    "GrLivArea": "AreaHabitable",
    "GarageCars": "VagasGaragem",
    "TotalBsmtSF": "AreaTotalPorão",
    "1stFlrSF": "Area1oAndar",
    "YearBuilt": "AnoConstrucao",
    "Neighborhood": "Bairro",
    "HouseStyle": "EstiloCasa",
}

# Para alguns nomes especiais com caracteres inválidos de variável:
EN_ALIAS = {"1stFlrSF": "X1stFlrSF"}  # alias amigável na UI
PT_ALIAS = {"Area1oAndar": "Area1oAndar"}  # alias se precisar

# Presets definidos em EN (serão convertidos p/ PT quando a base for PT)
PRESET_A_EN = ["OverallQual", "GrLivArea", "GarageCars"]
PRESET_B_EN = ["TotalBsmtSF", "1stFlrSF", "YearBuilt"]
PRESET_C_EN = ["Neighborhood", "HouseStyle", "OverallQual"]

def to_pt(cols_en: List[str]) -> List[str]:
    return [MAP_EN_PT.get(c, c) for c in cols_en]

def to_en(cols_pt: List[str]) -> List[str]:
    inv = {v: k for k, v in MAP_EN_PT.items()}
    return [inv.get(c, c) for c in cols_pt]

# =========================
# Utilidades
# =========================
def _load_df(language: str) -> pd.DataFrame:
    path = DATA_EN if language == "EN" else DATA_PT
    if not os.path.exists(path):
        raise FileNotFoundError(f"Arquivo de dados não encontrado: {path}")
    df = pd.read_csv(path)
    df = df.dropna(axis=1, how="all").drop_duplicates()
    return df

def _detect_target_col(df: pd.DataFrame, language: str) -> str:
    candidates = [TARGET_EN, TARGET_PT]
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: maior mediana numérica
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        raise ValueError("Base sem colunas numéricas para detectar target.")
    return max(num_cols, key=lambda c: df[c].median(skipna=True))

def _split_features(df: pd.DataFrame, target_col: str) -> Tuple[List[str], List[str]]:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    if target_col in num_cols: num_cols.remove(target_col)
    if target_col in cat_cols: cat_cols.remove(target_col)
    return num_cols, cat_cols

def _hist_target(df: pd.DataFrame, target_col: str, log_transform: bool) -> plt.Figure:
    data = df[target_col].dropna()
    if log_transform:
        data = np.log1p(data)
        title = f"Histograma de log(1+{target_col})"
    else:
        title = f"Histograma de {target_col}"
    fig = plt.figure()
    plt.hist(data, bins=40)
    plt.title(title); plt.xlabel(target_col); plt.ylabel("Frequência")
    return fig

def _scatter_examples(df: pd.DataFrame, target_col: str, num_cols: List[str]) -> List[plt.Figure]:
    figs = []
    for col in num_cols[:NUM_EXEMPLOS]:
        fig = plt.figure()
        plt.scatter(df[col], df[target_col])
        plt.xlabel(col); plt.ylabel(target_col); plt.title(f"{target_col} vs {col}")
        figs.append(fig)
    return figs

def _make_interaction(df: pd.DataFrame, a: str, b: str) -> Tuple[pd.DataFrame, str]:
    inter = f"{a}__x__{b}"
    if a not in df.columns or b not in df.columns:
        return df, inter
    if pd.api.types.is_numeric_dtype(df[a]) and pd.api.types.is_numeric_dtype(df[b]):
        df[inter] = df[a] * df[b]
    else:
        df[inter] = df[a].astype(str) + "__x__" + df[b].astype(str)
    return df, inter

def _compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    X_ = sm.add_constant(X, has_constant="add")
    rows = []
    for i, c in enumerate(X_.columns):
        if c == "const": continue
        try:
            v = variance_inflation_factor(X_.values, i)
            rows.append({"feature": c, "VIF": float(v)})
        except Exception:
            rows.append({"feature": c, "VIF": np.nan})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False)

def _fit_model(
    df: pd.DataFrame,
    target_col: str,
    features: List[str],
    inter_a: str,
    inter_b: str,
    model_type: str,
    alpha: float,
    log_target: bool,
    test_size: float
):
    df = df.copy()

    # Interação opcional
    inter_pair = None
    if inter_a and inter_b and inter_a != inter_b:
        df, inter_name = _make_interaction(df, inter_a, inter_b)
        if inter_name not in features:
            features = features + [inter_name]
        inter_pair = (inter_a, inter_b)

    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]

    y = df[target_col].astype(float)
    if log_target:
        y = np.log1p(y)

    X = df[features]

    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse=False), cat_cols),
        ],
        remainder="drop",
    )

    if model_type == "OLS":
        model = LinearRegression()
    elif model_type == "Ridge":
        model = Ridge(alpha=alpha, random_state=RANDOM_STATE)
    elif model_type == "Lasso":
        model = Lasso(alpha=alpha, random_state=RANDOM_STATE, max_iter=10000)
    else:
        model = HuberRegressor()

    pipe = Pipeline(steps=[("pre", pre), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )
    pipe.fit(X_train, y_train)

    y_pred_tr = pipe.predict(X_train)
    y_pred_te = pipe.predict(X_test)

    def _rmse(y_true, y_hat): return float(np.sqrt(mean_squared_error(y_true, y_hat)))

    summary = {
        "model": model_type,
        "alpha": float(alpha),
        "log_target": bool(log_target),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "R2_train": float(r2_score(y_train, y_pred_tr)),
        "R2_test": float(r2_score(y_test, y_pred_te)),
        "RMSE_train": _rmse(y_train, y_pred_tr),
        "RMSE_test": _rmse(y_test, y_pred_te),
        "MAE_train": float(mean_absolute_error(y_train, y_pred_tr)),
        "MAE_test": float(mean_absolute_error(y_test, y_pred_te)),
    }

    resid = y_test - y_pred_te

    # Resíduos vs Ajustados
    fig_res = plt.figure()
    plt.scatter(y_pred_te, resid)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Ajustados (teste)"); plt.ylabel("Resíduos"); plt.title("Resíduos vs Ajustados (teste)")

    # QQ-plot
    fig_qq = plt.figure()
    sm.ProbPlot(resid).qqplot(line="s")
    plt.title("Q-Q Plot dos Resíduos (teste)")

    # BP (homocedasticidade)
    try:
        X_test_tr = pipe.named_steps["pre"].transform(X_test)
        X_test_tr_sm = sm.add_constant(X_test_tr, has_constant="add")
        bp_lm, bp_lmp, bp_f, bp_fp = het_breuschpagan(resid, X_test_tr_sm)
    except Exception:
        bp_lm = bp_lmp = bp_f = bp_fp = np.nan

    summary.update({
        "BP_LM": float(bp_lm) if np.isfinite(bp_lm) else np.nan,
        "BP_pvalue": float(bp_lmp) if np.isfinite(bp_lmp) else np.nan,
        "DW": float(sm.stats.stattools.durbin_watson(resid))
    })

    # Shapiro
    try:
        sh_w, sh_p = stats.shapiro(resid)
        summary.update({"Shapiro_W": float(sh_w), "Shapiro_pvalue": float(sh_p)})
    except Exception:
        summary.update({"Shapiro_W": np.nan, "Shapiro_pvalue": np.nan})

    # VIF numéricas (treino)
    try:
        num_features = pipe.named_steps["pre"].transformers_[0][2]
        if len(num_features) >= 2:
            X_train_num = pipe.named_steps["pre"].named_transformers_["num"].transform(X_train[num_features])
            vif_df = _compute_vif(pd.DataFrame(X_train_num, columns=[f"NUM::{c}" for c in num_features]))
        else:
            vif_df = pd.DataFrame({"feature": [], "VIF": []})
    except Exception:
        vif_df = pd.DataFrame({"feature": [], "VIF": []})

    # Coeficientes (no espaço transformado)
    coef_rows = []
    try:
        mdl = pipe.named_steps["model"]
        if hasattr(mdl, "coef_"):
            out_cols = []
            out_cols += [f"NUM::{c}" for c in num_features] if len(num_features) else []
            cat_features = pipe.named_steps["pre"].transformers_[1][2]
            if len(cat_features):
                oh_names = pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(cat_features)
                out_cols += list(oh_names)
            for name, val in zip(out_cols, mdl.coef_):
                coef_rows.append({"feature": name, "coef": float(val)})
    except Exception:
        pass
    coef_df = pd.DataFrame(coef_rows).sort_values("coef", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)

    return summary, fig_res, fig_qq, vif_df, coef_df

def _interpretation(summary: Dict, log_target: bool) -> str:
    bullets = []
    bullets.append(f"Modelo: {summary['model']} (alpha={summary['alpha']:.3f}) | log_target={summary['log_target']}")
    bullets.append(f"R² (treino/teste): {summary['R2_train']:.3f} / {summary['R2_test']:.3f}")
    bullets.append(f"RMSE (treino/teste): {summary['RMSE_train']:.2f} / {summary['RMSE_test']:.2f}")
    bullets.append(f"MAE (treino/teste): {summary['MAE_train']:.2f} / {summary['MAE_test']:.2f}")
    if not math.isnan(summary.get("BP_pvalue", np.nan)):
        bullets.append(f"Breusch-Pagan p-valor: {summary['BP_pvalue']:.4f} (homocedasticidade)")
    if not math.isnan(summary.get("Shapiro_pvalue", np.nan)):
        bullets.append(f"Shapiro-Wilk p-valor: {summary['Shapiro_pvalue']:.4f} (normalidade)")
    bullets.append(f"Durbin-Watson: {summary['DW']:.3f} (autocorrelação dos resíduos)")
    advice = []
    if summary.get("R2_test", 0) < 0.5:
        advice.append("• R² baixo em teste: considere preditores adicionais/transformações.")
    if not math.isnan(summary.get("BP_pvalue", np.nan)) and summary["BP_pvalue"] < 0.05:
        advice.append("• Heterocedasticidade: avalie log(1+alvo), modelos robustos ou erros-padrão robustos.")
    if not math.isnan(summary.get("Shapiro_pvalue", np.nan)) and summary["Shapiro_pvalue"] < 0.05:
        advice.append("• Resíduos não-normais: verifique outliers, transformações e/ou Huber.")
    txt = "### Resultados e Interpretação (resumo)\n\n" + "\n".join(bullets)
    if advice: txt += "\n\n**Recomendações**\n" + "\n".join(advice)
    if log_target: txt += "\n\n*Obs.: coeficientes no espaço log(1+Y) sugerem impactos percentuais aproximados.*"
    return txt

# =========================
# UI (Gradio) — estilo anovaimob
# =========================
with gr.Blocks(title="Regressão Imobiliária — Ames (EN/PT)", css="""
#hero { display:flex; align-items:center; gap:16px; margin-bottom:8px; }
#hero img.logo { width:40px; height:40px; }
#hero img.banner { max-height:120px; border-radius:12px; }
.preset-row { gap: 8px; }
""") as demo:

    # Header com assets preservados
    with gr.Row(elem_id="hero"):
        gr.Image(ASSET_MARKER, label=None, show_label=False, elem_classes=["logo"])
        gr.Image(ASSET_HERO, label=None, show_label=False, elem_classes=["banner"])

    gr.Markdown("""
# **Regressão Imobiliária — Ames (PPCA/UnB)**
Este aplicativo executa **modelos de regressão** para explicar o preço de venda de imóveis (Ames Housing),
em **duas versões da base**: *original (EN)* e *traduzida (PT)*.  
Alinhei o fluxo ao seu **ANOVA app**: há **presets A/B/C** de preditores e a mesma organização visual.

**Como usar**
1. Escolha a **língua da base** (EN/PT). Por padrão, os CSVs locais são carregados de `data/ames.csv` e `data/ames_traduzido.csv`.
2. Opcionalmente, faça **upload** de um CSV.
3. Selecione **preditores** manualmente ou use os **botões de presets**.
4. (Opcional) Escolha dois preditores para criar **interação**.
5. Selecione o **modelo** (OLS/Ridge/Lasso/Robusto), ajuste `alpha` quando aplicável e rode a análise.

> O app mostra: **EDA (hist/dispersões)**, **métricas** (R², RMSE, MAE), **diagnósticos** (Shapiro, Breusch-Pagan, Durbin-Watson),
**VIF** e **coeficientes**, além de uma **interpretação automática**.
""")

    with gr.Row():
        lang = gr.Radio(["PT", "EN"], value="PT", label="Base (Idioma)")
        file_in = gr.File(label="Upload CSV (opcional)")

    btn_load = gr.Button("Carregar Base")

    df_state = gr.State()
    target_state = gr.State()
    all_cols_state = gr.State()
    num_state = gr.State()
    cat_state = gr.State()

    with gr.Row():
        target_txt = gr.Textbox(label="Coluna-alvo detectada", interactive=False)

    with gr.Row():
        predictors = gr.CheckboxGroup(choices=[], label="Selecione os preditores")

    with gr.Row():
        inter_a = gr.Dropdown(choices=[], label="Interação — A (opcional)")
        inter_b = gr.Dropdown(choices=[], label="Interação — B (opcional)")

    # Linha de presets ao estilo anovaimob
    with gr.Row(elem_classes=["preset-row"]):
        btn_preset_a = gr.Button("Preset A")
        btn_preset_b = gr.Button("Preset B")
        btn_preset_c = gr.Button("Preset C")
        btn_reset    = gr.Button("Limpar seleção")

    with gr.Row():
        model_type = gr.Radio(["OLS", "Ridge", "Lasso", "Robusto"], value="OLS", label="Modelo")
        alpha = gr.Slider(0.01, 50.0, value=1.0, step=0.01, label="alpha (Ridge/Lasso)")
        log_target = gr.Checkbox(value=False, label="Aplicar log(1+alvo)")
        test_size = gr.Slider(0.1, 0.4, value=0.2, step=0.05, label="Teste (%)")

    run_btn = gr.Button("Executar Análise")

    gr.Markdown("## Resultados")
    summary_out = gr.Dataframe(label="Resumo de métricas", interactive=False)

    with gr.Row():
        fig_hist = gr.Plot(label="Histograma do alvo")
        fig_res = gr.Plot(label="Resíduos vs Ajustados (teste)")
        fig_qq = gr.Plot(label="Q-Q Plot dos resíduos (teste)")

    gr.Markdown("### EDA — exemplos de dispersão (numéricas)")
    scatters = gr.Gallery(label="Scatter plots", columns=4, height=300)

    with gr.Row():
        vif_out = gr.Dataframe(label="VIF (numéricas)")
        coef_out = gr.Dataframe(label="Coeficientes (no espaço transformado)")

    interp_out = gr.Markdown()

    # --------- Callbacks ---------
    def _on_load(language, file):
        if file is not None:
            df = pd.read_csv(file.name).dropna(axis=1, how="all").drop_duplicates()
        else:
            df = _load_df(language)

        tgt = _detect_target_col(df, language)
        num_cols, cat_cols = _split_features(df, tgt)

        # Ordena colunas p/ UI; mantém alvo fora dos preditores
        cols_sorted = [c for c in df.columns if c != tgt]

        return (
            df, tgt, df.columns.tolist(), num_cols, cat_cols,
            tgt,
            gr.update(choices=cols_sorted, value=[]),
            gr.update(choices=df.columns.tolist()),
            gr.update(choices=df.columns.tolist()),
        )

    btn_load.click(
        _on_load,
        inputs=[lang, file_in],
        outputs=[df_state, target_state, all_cols_state, num_state, cat_state, target_txt, predictors, inter_a, inter_b],
    )

    # Presets — respeitando idioma EN/PT
    def _apply_preset(language, all_cols, preset_key):
        if not all_cols:
            raise gr.Error("Carregue a base primeiro.")
        if language == "EN":
            if preset_key == "A": cols = PRESET_A_EN
            elif preset_key == "B": cols = PRESET_B_EN
            else: cols = PRESET_C_EN
        else:
            if preset_key == "A": cols = to_pt(PRESET_A_EN)
            elif preset_key == "B": cols = to_pt(PRESET_B_EN)
            else: cols = to_pt(PRESET_C_EN)
        # filtra apenas os que existem na base
        cols = [c for c in cols if c in all_cols]
        return gr.update(value=cols)

    btn_preset_a.click(_apply_preset, inputs=[lang, all_cols_state, gr.State("A")], outputs=[predictors])
    btn_preset_b.click(_apply_preset, inputs=[lang, all_cols_state, gr.State("B")], outputs=[predictors])
    btn_preset_c.click(_apply_preset, inputs=[lang, all_cols_state, gr.State("C")], outputs=[predictors])

    def _reset_sel():
        return gr.update(value=[])
    btn_reset.click(_reset_sel, outputs=[predictors])

    # Execução
    def run_analysis(df, target_col, features, interA, interB, model, alpha, logy, test_sz):
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            raise gr.Error("Carregue a base primeiro.")
        if target_col not in df.columns:
            raise gr.Error("Coluna-alvo não encontrada na base.")
        features = [f for f in (features or []) if f in df.columns]
        if not features:
            raise gr.Error("Selecione ao menos 1 preditor.")
        summary, fig_resid, fig_qqp, vif_df, coef_df = _fit_model(
            df, target_col, features, interA or "", interB or "",
            model, alpha, logy, test_sz
        )
        # EDA
        num_cols, _ = _split_features(df, target_col)
        fig_hist_ = _hist_target(df, target_col, logy)
        figs_scatter = _scatter_examples(df, target_col, num_cols)

        summary_df = pd.DataFrame([summary])
        interp = _interpretation(summary, logy)

        return summary_df, fig_hist_, figs_scatter, fig_resid, fig_qqp, vif_df, coef_df, interp

    run_btn.click(
        run_analysis,
        inputs=[df_state, target_state, predictors, inter_a, inter_b, model_type, alpha, log_target, test_size],
        outputs=[summary_out, fig_hist, scatters, fig_res, fig_qq, vif_out, coef_out, interp_out]
    )

if __name__ == "__main__":
    demo.launch()
