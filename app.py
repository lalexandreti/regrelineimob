# app.py — Tarefa 4 (PPCA/UnB): Regressão Linear no Ames Housing
# Autor: <seu_nome_aqui>
# Descrição: App Gradio para EDA, modelagem (OLS, Ridge, Lasso, Robusta),
# diagnóstico de pressupostos, interação entre variáveis e métricas (R², RMSE, MAE).
# Observação: app funciona 100% offline em Hugging Face Spaces.

import os
import io
import math
import textwrap
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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

import gradio as gr

# =====================
# Configurações gerais
# =====================
DATA_DEFAULT = "data/ames.csv"  # coloque o arquivo local do Ames aqui
TARGET_COL_EN = "SalePrice"
TARGET_COL_PT = "PrecoVenda"
RANDOM_STATE = 42

NUM_EXEMPLOS = 8  # número de pares (X vs SalePrice) no EDA que viram figuras

# =====================
# Utilidades de dados
# =====================

def _detect_target_col(df: pd.DataFrame) -> str:
    if TARGET_COL_EN in df.columns:
        return TARGET_COL_EN
    if TARGET_COL_PT in df.columns:
        return TARGET_COL_PT
    # último recurso: tenta encontrar coluna numérica com maior correlação com preço
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) == 0:
        raise ValueError("Base sem colunas numéricas. Informe uma base válida do Ames.")
    # chute: a maior mediana
    return max(num_cols, key=lambda c: df[c].median(skipna=True))


def _basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    # remove colunas totalmente vazias
    df = df.dropna(axis=1, how='all')
    # drop duplicatas
    df = df.drop_duplicates()
    return df


def _split_features(df: pd.DataFrame, target_col: str) -> Tuple[List[str], List[str]]:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
    if target_col in num_cols:
        num_cols.remove(target_col)
    if target_col in cat_cols:
        cat_cols.remove(target_col)
    return num_cols, cat_cols


def _make_interaction(df: pd.DataFrame, a: str, b: str) -> Tuple[pd.DataFrame, str]:
    inter_name = f"{a}__x__{b}"
    if a not in df.columns or b not in df.columns:
        return df, inter_name
    # se ambas forem numéricas -> multiplicação direta; se houver categórica, deixamos para OneHot posteriormente.
    if pd.api.types.is_numeric_dtype(df[a]) and pd.api.types.is_numeric_dtype(df[b]):
        df[inter_name] = df[a] * df[b]
    else:
        # marcamos a interação para pós OneHot usando ColumnTransformer + PolynomialFeatures seria ideal,
        # mas aqui vamos criar combinação textual simples, que o OneHot tratará.
        df[inter_name] = df[a].astype(str) + "__x__" + df[b].astype(str)
    return df, inter_name


def _compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    # adiciona constante para VIF do statsmodels
    X_ = sm.add_constant(X, has_constant='add')
    vifs = []
    cols = X_.columns
    for i in range(1, len(cols)):  # pula a constante
        try:
            vif_val = variance_inflation_factor(X_.values, i)
        except Exception:
            vif_val = np.nan
        vifs.append({"feature": cols[i], "VIF": float(vif_val) if np.isfinite(vif_val) else np.nan})
    return pd.DataFrame(vifs).sort_values("VIF", ascending=False)


# =====================
# EDA (Figuras)
# =====================

def _hist_target(df: pd.DataFrame, target_col: str, log_transform: bool) -> plt.Figure:
    data = df[target_col].dropna()
    if log_transform:
        data = np.log1p(data)
        title = f"Histograma de log(1+{target_col})"
    else:
        title = f"Histograma de {target_col}"
    fig = plt.figure()
    plt.hist(data.dropna(), bins=40)
    plt.title(title)
    plt.xlabel(target_col)
    plt.ylabel("Frequência")
    return fig


def _scatter_examples(df: pd.DataFrame, target_col: str, num_cols: List[str]) -> List[plt.Figure]:
    figs = []
    for col in num_cols[:NUM_EXEMPLOS]:
        fig = plt.figure()
        plt.scatter(df[col], df[target_col])
        plt.xlabel(col)
        plt.ylabel(target_col)
        plt.title(f"{target_col} vs {col}")
        figs.append(fig)
    return figs


# =====================
# Modelagem
# =====================

def _fit_model(
    df: pd.DataFrame,
    target_col: str,
    features: List[str],
    interaction_pair: Optional[Tuple[str, str]] = None,
    model_type: str = "OLS",
    alpha: float = 1.0,
    log_target: bool = False,
    test_size: float = 0.2,
) -> Tuple[Dict, Optional[plt.Figure], Optional[plt.Figure], Optional[pd.DataFrame], pd.DataFrame]:
    """
    Retorna (summary_dict, fig_residuals, fig_qq, vif_df, coef_df)
    """
    df = df.copy()

    # Cria interação, se pedida
    inter_name = None
    if interaction_pair and interaction_pair[0] and interaction_pair[1]:
        df, inter_name = _make_interaction(df, interaction_pair[0], interaction_pair[1])
        if inter_name not in features:
            features = features + [inter_name]

    # Divide tipos de colunas
    num_cols = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]

    y = df[target_col].astype(float)
    if log_target:
        y = np.log1p(y)

    X = df[features]

    # Pré-processamento: Numeric -> StandardScaler; Categórico -> OneHot
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(with_mean=True, with_std=True), num_cols),
            ("cat", OneHotEncoder(handle_unknown='ignore', sparse=False), cat_cols),
        ], remainder='drop'
    )

    # Modelo
    if model_type == "OLS":
        model = LinearRegression()
    elif model_type == "Ridge":
        model = Ridge(alpha=alpha, random_state=RANDOM_STATE)
    elif model_type == "Lasso":
        model = Lasso(alpha=alpha, random_state=RANDOM_STATE, max_iter=10000)
    elif model_type == "Robusto":
        # Huber não aceita y log-transform sem problemas, mas ok.
        model = HuberRegressor()
    else:
        raise ValueError("Tipo de modelo inválido.")

    pipe = Pipeline(steps=[("pre", pre), ("model", model)])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE)
    pipe.fit(X_train, y_train)

    y_pred_train = pipe.predict(X_train)
    y_pred_test = pipe.predict(X_test)

    # Métricas
    def _rmse(y_true, y_hat):
        return float(np.sqrt(mean_squared_error(y_true, y_hat)))

    summary = {
        "model": model_type,
        "alpha": float(alpha),
        "log_target": bool(log_target),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "R2_train": float(r2_score(y_train, y_pred_train)),
        "R2_test": float(r2_score(y_test, y_pred_test)),
        "RMSE_train": _rmse(y_train, y_pred_train),
        "RMSE_test": _rmse(y_test, y_pred_test),
        "MAE_train": float(mean_absolute_error(y_train, y_pred_train)),
        "MAE_test": float(mean_absolute_error(y_test, y_pred_test)),
    }

    # Diagnóstico (resíduos)
    # Aproximação dos resíduos no espaço pós-transformado: usamos preditos e y
    resid = y_test - y_pred_test

    fig_res = plt.figure()
    plt.scatter(y_pred_test, resid)
    plt.axhline(0, linestyle='--')
    plt.xlabel("Ajustados (teste)")
    plt.ylabel("Resíduos")
    plt.title("Resíduos vs Ajustados")

    # QQ-plot
    fig_qq = plt.figure()
    sm.ProbPlot(resid).qqplot(line="s")
    plt.title("Q-Q Plot dos Resíduos (teste)")

    # Homocedasticidade (Breusch-Pagan)
    # Para o BP, precisamos de uma matriz X numérica; pegamos a saída transformada do preprocessor
    X_train_tr = pipe.named_steps['pre'].fit_transform(X_train)
    X_test_tr = pipe.named_steps['pre'].transform(X_test)
    X_test_tr_sm = sm.add_constant(X_test_tr, has_constant='add')
    try:
        bp_lm, bp_lmpval, bp_f, bp_fpval = het_breuschpagan(resid, X_test_tr_sm)
    except Exception:
        bp_lm = bp_lmpval = bp_f = bp_fpval = np.nan

    summary.update({
        "BP_LM": float(bp_lm) if np.isfinite(bp_lm) else np.nan,
        "BP_pvalue": float(bp_lmpval) if np.isfinite(bp_lmpval) else np.nan,
        "DW": float(sm.stats.stattools.durbin_watson(resid))
    })

    # Normalidade (Shapiro)
    try:
        sh_w, sh_p = stats.shapiro(resid)
        summary.update({"Shapiro_W": float(sh_w), "Shapiro_pvalue": float(sh_p)})
    except Exception:
        summary.update({"Shapiro_W": np.nan, "Shapiro_pvalue": np.nan})

    # VIF (em treino) — apenas para colunas numéricas após one-hot -> selecionamos somente numéricas originais padronizadas
    # Para VIF mais interpretável, refazemos um DataFrame das features transformadas com nomes de colunas
    preproc = pipe.named_steps['pre']
    num_features = preproc.transformers_[0][2]
    cat_transformer: OneHotEncoder = preproc.transformers_[1][1]
    cat_features = preproc.transformers_[1][2]

    X_train_num = preproc.named_transformers_['num'].transform(X_train[num_features]) if len(num_features) else np.empty((len(X_train), 0))

    # VIF apenas nas numéricas padronizadas
    if X_train_num.shape[1] >= 2:
        vif_df = _compute_vif(pd.DataFrame(X_train_num, columns=[f"NUM::{c}" for c in num_features]))
    else:
        vif_df = pd.DataFrame({"feature": [], "VIF": []})

    # Coeficientes (aproximação via regressão linear com saída transformada)
    # Para obter coeficientes no espaço transformado, acessamos o step 'model' quando for linear/ridge/lasso
    coef_rows = []
    try:
        mdl = pipe.named_steps['model']
        if hasattr(mdl, 'coef_'):
            # nomes das colunas transformadas
            out_cols = []
            out_cols += [f"NUM::{c}" for c in num_features]
            if len(cat_features):
                cat_names = mdl.feature_names_in_ if hasattr(mdl, 'feature_names_in_') else None
                # melhor: extrair nomes do OneHotEncoder
                oh_names = preproc.named_transformers_['cat'].get_feature_names_out(cat_features) if len(cat_features) else []
                out_cols += list(oh_names)
            for name, val in zip(out_cols, mdl.coef_):
                coef_rows.append({"feature": name, "coef": float(val)})
    except Exception:
        pass
    coef_df = pd.DataFrame(coef_rows)

    return summary, fig_res, fig_qq, vif_df, coef_df


# =====================
# Interface (Gradio)
# =====================

def _load_default_df() -> pd.DataFrame:
    if os.path.exists(DATA_DEFAULT):
        return pd.read_csv(DATA_DEFAULT)
    raise FileNotFoundError(
        f"Arquivo padrão '{DATA_DEFAULT}' não encontrado. Faça upload do Ames (CSV)."
    )


def load_data(file: Optional[gr.File]) -> Tuple[pd.DataFrame, str, List[str], List[str]]:
    if file is None:
        df = _basic_clean(_load_default_df())
    else:
        df = _basic_clean(pd.read_csv(file.name))

    target_col = _detect_target_col(df)
    num_cols, cat_cols = _split_features(df, target_col)

    return df, target_col, num_cols, cat_cols


def run_analysis(df: pd.DataFrame, target_col: str,
                 features: List[str],
                 inter_a: str, inter_b: str,
                 model_type: str, alpha: float,
                 log_target: bool, test_size: float):

    if df is None or len(df) == 0:
        raise gr.Error("Carregue uma base válida.")

    if target_col not in df.columns:
        raise gr.Error("Coluna alvo não encontrada na base.")

    # valida features
    features = [f for f in features if f in df.columns]
    if len(features) == 0:
        raise gr.Error("Selecione ao menos 1 preditor.")

    inter_pair = None
    if inter_a and inter_b and inter_a != inter_b:
        inter_pair = (inter_a, inter_b)

    summary, fig_res, fig_qq, vif_df, coef_df = _fit_model(
        df=df,
        target_col=target_col,
        features=features,
        interaction_pair=inter_pair,
        model_type=model_type,
        alpha=alpha,
        log_target=log_target,
        test_size=test_size,
    )

    # EDA
    num_cols, _ = _split_features(df, target_col)
    fig_hist = _hist_target(df, target_col, log_target)
    figs_scatter = _scatter_examples(df, target_col, num_cols)

    # Tabelas formatadas
    summary_df = pd.DataFrame([summary])
    vif_df = vif_df.reset_index(drop=True)
    coef_df = coef_df.sort_values("coef", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)

    # Interpretação básica
    interp = _interpretation(summary, log_target)

    return summary_df, fig_hist, figs_scatter, fig_res, fig_qq, vif_df, coef_df, interp


def _interpretation(summary: Dict, log_target: bool) -> str:
    bullets = []
    bullets.append(f"Modelo: {summary['model']} (alpha={summary['alpha']:.3f}) | log_target={summary['log_target']}")
    bullets.append(f"R² (treino/teste): {summary['R2_train']:.3f} / {summary['R2_test']:.3f}")
    bullets.append(f"RMSE (treino/teste): {summary['RMSE_train']:.2f} / {summary['RMSE_test']:.2f}")
    bullets.append(f"MAE (treino/teste): {summary['MAE_train']:.2f} / {summary['MAE_test']:.2f}")
    if not math.isnan(summary.get('BP_pvalue', np.nan)):
        bullets.append(f"Breusch-Pagan p-valor: {summary['BP_pvalue']:.4f} (homocedasticidade)")
    if not math.isnan(summary.get('Shapiro_pvalue', np.nan)):
        bullets.append(f"Shapiro-Wilk p-valor: {summary['Shapiro_pvalue']:.4f} (normalidade)")
    bullets.append(f"Durbin-Watson: {summary['DW']:.3f} (autocorrelação dos resíduos)")

    advice = []
    if summary.get('R2_test', 0) < 0.5:
        advice.append("• Baixo R² em teste: considere mais variáveis relevantes ou transformação do alvo/preditores.")
    if not math.isnan(summary.get('BP_pvalue', np.nan)) and summary['BP_pvalue'] < 0.05:
        advice.append("• Evidência de heterocedasticidade: avalie log-transform no alvo, uso de modelos robustos ou erros-padrão robustos.")
    if not math.isnan(summary.get('Shapiro_pvalue', np.nan)) and summary['Shapiro_pvalue'] < 0.05:
        advice.append("• Resíduos não-normais: checar outliers, transformações ou métodos robustos (Huber).")

    txt = "Resultados e interpretação (resumo):\n\n" + "\n".join(bullets)
    if advice:
        txt += "\n\nRecomendações:\n" + "\n".join(advice)
    if log_target:
        txt += "\n\nObs.: Coeficientes são no espaço log(1+Y); impactos percentuais aproximados."
    return txt


# =====================
# Montagem da UI
# =====================
with gr.Blocks(title="Regressão Imobiliária — Ames (Tarefa 4)") as demo:
    gr.Markdown("""
    # Tarefa 4 — Regressão Linear (Ames Housing)
    **PPCA/UnB — AEDI**

    1) Faça upload do CSV do Ames **ou** use a base padrão embutida em `data/ames.csv`.
    2) Selecione a coluna-alvo (detectada automaticamente) e os preditores.
    3) Opcional: habilite **log(1+alvo)** e **interação** entre dois preditores.
    4) Escolha o modelo (OLS, Ridge, Lasso, Robusto) e rode a análise.

    > O app gera EDA, métricas (R², RMSE, MAE), diagnósticos (BP, Shapiro, DW), VIF e uma interpretação automática.
    """)

    with gr.Row():
        file_in = gr.File(label="Upload do Ames CSV (opcional)")
        btn_load = gr.Button("Carregar Base")

    df_state = gr.State()
    target_state = gr.State()
    num_state = gr.State()
    cat_state = gr.State()

    with gr.Row():
        target_txt = gr.Textbox(label="Coluna-alvo detectada", interactive=False)

    with gr.Row():
        predictors = gr.CheckboxGroup(choices=[], label="Selecione os preditores")

    with gr.Row():
        inter_a = gr.Dropdown(choices=[], label="Interação — A (opcional)")
        inter_b = gr.Dropdown(choices=[], label="Interação — B (opcional)")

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
        vif_out = gr.Dataframe(label="VIF (apenas preditores numéricos)")
        coef_out = gr.Dataframe(label="Coeficientes (no espaço transformado)")

    interp_out = gr.Markdown(label="Interpretação")

    def _on_load(file):
        df, tgt, num_cols, cat_cols = load_data(file)
        cols_sorted = [c for c in df.columns if c != tgt]
        return (
            df, tgt, num_cols, cat_cols,
            tgt,
            gr.update(choices=cols_sorted, value=[]),
            gr.update(choices=df.columns.tolist()),
            gr.update(choices=df.columns.tolist()),
        )

    btn_load.click(
        _on_load,
        inputs=[file_in],
        outputs=[df_state, target_state, num_state, cat_state, target_txt, predictors, inter_a, inter_b],
    )

    run_btn.click(
        run_analysis,
        inputs=[df_state, target_state, predictors, inter_a, inter_b, model_type, alpha, log_target, test_size],
        outputs=[summary_out, fig_hist, scatters, fig_res, fig_qq, vif_out, coef_out, interp_out],
    )

if __name__ == "__main__":
    demo.launch()


# =====================
# requirements.txt (coloque em arquivo separado com este conteúdo)
# gradio>=4.44.0
# pandas>=2.0.0
# numpy>=1.24.0
# scikit-learn>=1.3.0
# scipy>=1.10.0
# statsmodels>=0.14.0
# matplotlib>=3.7.0
