# -*- coding: utf-8 -*-

# -------------------------- PPCA/UnB — Ames Housing
# -------------------------- REGRESSÃO (OLS/Ridge/Lasso/Robusta) em SalePrice / Preço de venda
# -------------------------- Seleção de 3 características exatas ou 3 configurações pré-definidas (A…G),
# -------------------------- preservando marcador/rodapé e mapeamento EN↔PT do app anovaimob.

import os, io, math, re, unicodedata, traceback
from typing import Optional, List, Tuple, Dict

import numpy as np
import pandas as pd
import gradio as gr

import matplotlib
matplotlib.use("Agg")  # necessário em ambiente headless
import matplotlib.pyplot as plt
from PIL import Image

from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, HuberRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# --------------------------
# CONFIG do topo/rodapé (preservar do anovaimob)
# --------------------------

AUTHOR_NAME = "Luiz Alexandre Rodrigues Silva"

ASSETS = {
    "top_logo": "assets/MARCADOR.png",   # mesmo marcador do anovaimob
    "ppca_logo": "assets/logo_ppca.png", # opcional; manter se existir
}

DEFAULT_DATA_CANDIDATES = [
    os.path.join("data", "ames.csv"),
    os.path.join("data", "AmesHousing.csv"),
    os.path.join("data", "ames_traduzido.csv"),
    "ames.csv",
    "AmesHousing.csv",
    "ames_traduzido.csv",
]

HEADER_MD = f"""
# 🏡📈 REGRESSÃO — Ames Housing, usando a tabela traduzida (UnB/PPCA) 🧮

- **Mestrando:** {AUTHOR_NAME}
- **Análise Estatística de Dados e Informações - PPCA/UnB**
- **Outubro de 2025**

Selecione **exatamente 3 características** ou use um dos **presets (A...G)** para ajustar um modelo de regressão (OLS/Ridge/Lasso/Robusto).
O botão **RODAR** só fica habilitado quando **3 características** forem selecionadas.
Use **Limpar** após uma execução para liberar memória e manter a aplicação responsiva.
"""

FOOTER_MD = """
Compatível com bases Ames em inglês ou traduzidas (colunas com acentos/espaços), mantendo o mesmo padrão do app **ANOVA (anovaimob)**.
Programa de Pós-Graduação em Computação Aplicada (PPCA) — Universidade de Brasília (UnB).
"""

CUSTOM_CSS = """
label.svelte-1ipelgc input[type="checkbox"] + span {
  border-radius: 999px !important;
  padding: 6px 12px !important;
  border: 1px solid var(--border-color-primary);
}
.svelte-1ipelgc img, .gr-image img {
  margin-left: auto; margin-right: auto; display: block;
}
.markdown-body table {
  border-collapse: collapse;
}
.markdown-body table td, 
.markdown-body table th {
  border: 1px solid var(--border-color-primary);
  padding: 6px 10px;
}
"""

# --------------------------
# UTILs (mesmo estilo do anovaimob)
# --------------------------

def _file_or_none(p: str) -> Optional[str]:
    return p if os.path.exists(p) else None

def _msg_ok(s: str) -> str:   return f"✔️ {s}"
def _msg_warn(s: str) -> str: return f"⚠️ {s}"
def _msg_err(s: str) -> str:  return f"❌ {s}"

def _fig_to_numpy(fig) -> np.ndarray:
    """Converte fig matplotlib em ndarray para gr.Image(type='numpy') e libera memória."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGBA")
    arr = np.array(im)
    im.close()
    buf.close()
    return arr

def _fmt_num_pt(v: float, casas: int = 2) -> str:
    """Formata número no padrão pt-BR: milhar com ponto e decimal com vírgula."""
    try:
        if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
            return "-"
        s = f"{float(v):,.{casas}f}"
        return s.replace(",", "§").replace(".", ",").replace("§", ".")
    except Exception:
        return str(v)

def _norm(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s

# Helpers de apresentação
def _round_float(x, nd=3):
    try:
        return float(round(float(x), nd))
    except Exception:
        return x

def _fmt_metric(v, nd=3):
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "-"
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)

def _prettify_feature_name(raw: str, cat_cols: List[str]) -> str:
    # NUM::X -> "X (num)"
    if raw.startswith("NUM::"):
        return raw[5:] + " (num)"
    # Cat OH: "Col_Valor" -> "Col = Valor"
    for c in cat_cols:
        prefix = c + "_"
        if raw.startswith(prefix):
            return f"{c} = {raw[len(prefix):]}"
    return raw

# --------------------------
# TARGET — detecção (aliases EN↔PT) — inclui seu CSV
# --------------------------

TARGET_ALIASES = [
    "SalePrice", "Sale Price", "Sale_Price",
    "PrecoVenda", "PreçoVenda", "Preço_Venda", "Preco_Venda",
    "Preco de Venda", "Preço de Venda", "ValorVenda", "Valor_Venda",
    "preco_venda_usd"  # alvo do ames_traduzido.csv
]

def detectar_target(df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    nmap = {_norm(c): c for c in cols}
    for alias in TARGET_ALIASES:
        key = _norm(alias)
        if key in nmap:
            return nmap[key]
    for c in cols:
        if "price" in _norm(c):
            return c
    return None

# --------------------------
# MAPEAMENTO DE TRADUÇÃO — reaproveitado e expandido com nomes REAIS do seu CSV
# --------------------------

FEATURE_ALIASES: Dict[str, List[str]] = {
    # Localização
    "Bairro": ["Neighborhood", "Bairro", "Bairros", "bairro"],

    # Garagem
    "Tipo de Garagem": ["GarageType", "TipoGaragem", "Tipo de Garagem", "tipo_garagem"],
    "Acabamento da Garagem": ["GarageFinish", "AcabamentoGaragem", "Acabamento da Garagem", "acabamento_garagem"],
    "Condição da Garagem": ["GarageCond", "CondicaoGaragem", "CondiçãoGaragem", "Condição da Garagem", "condicao_garagem"],
    "Qualidade da Garagem": ["GarageQual", "QualidadeGaragem", "Qualidade da Garagem", "qualidade_garagem"],
    "Garagem (carros)": ["GarageCars", "garagem_carros"],

    # Lareira
    "Qualidade da Lareira": ["FireplaceQu", "QualidadeLareira", "Qualidade da Lareira", "qualidade_lareira"],

    # Condição/qualidade geral
    "Condição Geral": ["OverallCond", "Overall Cond", "CondicaoGeral", "CondiçãoGeral", "Condição Geral", "condicao_geral_1a10"],
    "Qualidade Geral": ["OverallQual", "Overall Qual", "QualidadeGeral", "Qualidade Geral", "qualidade_geral_1a10"],

    # Estilo/Tipo construção
    "Estilo da Casa": ["HouseStyle", "House Style", "EstiloCasa", "Estilo da Casa", "estilo_casa"],
    "Tipo de Construção": ["BldgType", "Bldg Type", "TipoConstrucao", "Tipo de Construção", "tipo_construcao"],

    # Sistemas e outros
    "Ar Condicionado Central": ["CentralAir", "ArCondicionadoCentral", "Ar Condicionado Central", "ar_condicionado_central"],
    "Fundação": ["Foundation", "Fundacao", "Fundação", "fundacao"],
    "Aquecimento": ["Heating", "Aquecimento", "aquecimento"],
    "Qualidade do Aquecimento": ["qualidade_aquecimento"],
    "Elétrica": ["Electrical", "Eletrica", "Elétrica", "sistema_eletrico"],

    # Materiais / exterior
    "Material Exterior (1)": ["Exterior1st", "MaterialExterior1", "RevestimentoExterno1", "Material Exterior 1", "revestimento_externo_1"],
    "Material Exterior (2)": ["Exterior2nd", "MaterialExterior2", "RevestimentoExterno2", "Material Exterior 2", "revestimento_externo_2"],
    "Material da Fachada": ["MasVnrType", "TipoRevestimentoAlvenaria", "Material de Alvenaria", "tipo_revest_mas"],

    # Telhado
    "Tipo de Telhado": ["RoofStyle", "EstiloTelhado", "Tipo de Cobertura", "Tipo da Cobertura", "estilo_telhado"],
    "Material do Telhado": ["RoofMatl", "MaterialTelhado", "Material da Cobertura", "material_telhado"],

    # Porão / Cozinha
    "Cozinhas (solo)": ["Kitchens", "cozinhas_solo"],
    "Qualidade da Cozinha": ["KitchenQual", "QualidadeCozinha", "qualidade_cozinha"],
    "Qualidade do Porão": ["BsmtQual", "QualidadePorão", "QualidadePorao", "qualidade_porao"],
    "Condição do Porão": ["BsmtCond", "CondicaoPorao", "CondiçãoPorão", "condicao_porao"],
    "Exposição do Porão": ["BsmtExposure", "ExposicaoPorao", "ExposiçãoPorão", "exposicao_porao"],

    # Lote / Zona
    "Forma do Lote": ["LotShape", "FormaLote", "formato_lote"],
    "Configuração do Lote": ["LotConfig", "ConfiguracaoLote", "configuracao_lote"],
    "Zoneamento": ["MSZoning", "Zoneamento", "zoneamento_municipal"],
    "Tipo de Rua": ["Street", "tipo_rua_acesso"],
    "Tipo de Beco": ["Alley", "tipo_beco_acesso"],

    # Quartis (criadas no carregamento)
    "Ano de Construção (Q1..Q4)": ["YearBuilt_Q"],
    "Ano de Reforma (Q1..Q4)": ["YearRemodAdd_Q"],

    # ▼▼▼ Novas etiquetas úteis (numéricas)
    "Área do Lote (ft²)": ["LotArea", "area_lote_pes2"],
    "Área Habitável (solo, ft²)": ["GrLivArea", "area_habitavel_solo_pes2"],
    "Área 1º Andar (ft²)": ["1stFlrSF", "area_1_andar_pes2"],
    "Área 2º Andar (ft²)": ["2ndFlrSF", "area_2_andar_pes2"],
    "Área Garagem (ft²)": ["GarageArea", "area_garagem_pes2"],
    "Banheiros completos (solo)": ["FullBath", "banheiros_completos_solo"],
    "Banheiros meio (solo)": ["HalfBath", "banheiros_meio_solo"],
    "Banheiro completo (porão)": ["banheiro_completo_porao"],
    "Banheiro meio (porão)": ["banheiro_meio_porao"],
    "Quartos (solo)": ["BedroomAbvGr", "quartos_solo"],
}

LEGACY_TAGS_EN = [
    "Neighborhood", "GarageType", "GarageFinish", "GarageCond", "GarageQual",
    "FireplaceQu", "OverallCond", "OverallQual", "Electrical",
    "HouseStyle", "BldgType", "CentralAir", "Foundation", "Heating",
    "YearBuilt_Q", "YearRemodAdd_Q",
    "Exterior1st", "Exterior2nd", "MasVnrType", "RoofStyle", "RoofMatl",
    "KitchenQual", "BsmtQual", "BsmtCond", "BsmtExposure", "LotShape",
    "LotConfig", "MSZoning", "Street", "Alley",
    "LotArea", "GrLivArea", "1stFlrSF", "2ndFlrSF", "GarageArea",
    "FullBath", "HalfBath", "BedroomAbvGr", "GarageCars"
]

def resolve_feature(display_or_column: str, df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    normmap = {_norm(c): c for c in cols}
    if _norm(display_or_column) in normmap:
        return normmap[_norm(display_or_column)]
    if display_or_column in FEATURE_ALIASES:
        for al in FEATURE_ALIASES[display_or_column]:
            if _norm(al) in normmap:
                return normmap[_norm(al)]
    for al in LEGACY_TAGS_EN:
        if _norm(display_or_column) == _norm(al) and _norm(al) in normmap:
            return normmap[_norm(al)]
    key = _norm(display_or_column)
    for c in cols:
        if key and (key in _norm(c) or _norm(c) in key):
            return c
    return None

# --------------------------
# QUARTIS (EN ↔ PT) — inclui seus snake_case
# --------------------------

YEARBUILT_ALIASES = [
    "YearBuilt", "AnoConstrucao", "AnoConstrução", "Ano de Construção",
    "Ano_Construcao", "Ano_Construção", "ano_construcao"
]
YEARREMOD_ALIASES = [
    "YearRemodAdd", "AnoReforma", "Ano de Reforma", "AnoReformaOuAdicao",
    "Ano Reforma ou Adição", "Ano_Reforma", "Ano_Reforma_ou_Adicao",
    "Ano de Reforma ou Adição", "ano_reforma_ou_adicao"
]

def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cand_norm = {_norm(x) for x in candidates}
    for c in df.columns:
        if _norm(c) in cand_norm:
            return c
    return None

def _ensure_quartile_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "YearBuilt_Q" not in df.columns:
        src_yb = "YearBuilt" if "YearBuilt" in df.columns else _find_col(df, YEARBUILT_ALIASES)
        if src_yb is not None:
            s = pd.to_numeric(df[src_yb], errors="coerce")
            try:
                df["YearBuilt_Q"] = pd.qcut(s, 4, labels=["Q1","Q2","Q3","Q4"])
            except Exception:
                df["YearBuilt_Q"] = pd.cut(s, bins=4, labels=["Q1","Q2","Q3","Q4"])

    if "YearRemodAdd_Q" not in df.columns:
        src_yr = "YearRemodAdd" if "YearRemodAdd" in df.columns else _find_col(df, YEARREMOD_ALIASES)
        if src_yr is not None:
            s = pd.to_numeric(df[src_yr], errors="coerce")
            try:
                df["YearRemodAdd_Q"] = pd.qcut(s, 4, labels=["Q1","Q2","Q3","Q4"])
            except Exception:
                df["YearRemodAdd_Q"] = pd.cut(s, bins=4, labels=["Q1","Q2","Q3","Q4"])

    return df

# --------------------------
# DADOS
# --------------------------

def carregar_dados(arquivo: Optional[gr.File]):
    """Carrega CSV do upload ou dos paths padrão e garante YearBuilt_Q / YearRemodAdd_Q."""
    try:
        if arquivo is not None and hasattr(arquivo, "name"):
            df = pd.read_csv(arquivo.name)
            df = _ensure_quartile_cols(df)
            return df, _msg_ok(f"CSV carregado do upload: {os.path.basename(arquivo.name)}")
        for p in DEFAULT_DATA_CANDIDATES:
            if os.path.exists(p):
                df = pd.read_csv(p)
                df = _ensure_quartile_cols(df)
                return df, _msg_ok(f"CSV carregado de: {p}")
        return None, _msg_warn("Nenhum CSV encontrado. Envie um arquivo ou coloque data/ames*.csv no repositório.")
    except Exception as e:
        return None, _msg_err(f"Falha ao ler CSV: {e}")

# --------------------------
# EDA simples do alvo
# --------------------------

def eda_alvo(df: pd.DataFrame, target_col: str):
    if target_col not in df.columns:
        return _msg_err(f"Coluna alvo '{target_col}' não encontrada."), None

    y = pd.to_numeric(df[target_col], errors="coerce").dropna()
    desc = y.describe(percentiles=[0.25, 0.5, 0.75])

    linhas = [
        f"### Resumo do alvo **{target_col}**",
        "",
        "| Medida | Valor |",
        "|---:|---:|",
        f"| Contagem | {int(desc['count']):,}".replace(",", "."),
        f"| Média | { _fmt_num_pt(desc['mean'], 2) } |",
        f"| Desvio-padrão | { _fmt_num_pt(desc['std'], 2) } |",
        f"| Mínimo | { _fmt_num_pt(desc['min'], 2) } |",
        f"| Q1 | { _fmt_num_pt(desc['25%'], 2) } |",
        f"| Mediana | { _fmt_num_pt(desc['50%'], 2) } |",
        f"| Q3 | { _fmt_num_pt(desc['75%'], 2) } |",
        f"| Máximo | { _fmt_num_pt(desc['max'], 2) } |",
        "",
    ]
    texto_md = "\n".join(linhas)

    fig = plt.figure(figsize=(6, 4))
    plt.hist(y, bins=40)
    plt.title(f"Histograma de {target_col}")
    plt.xlabel(target_col); plt.ylabel("Frequência")
    hist_np = _fig_to_numpy(fig)

    return texto_md, hist_np

# --------------------------
# REGRESSÃO — pipeline com OLS / Ridge / Lasso / Huber
# --------------------------

def _compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    X_ = sm.add_constant(X, has_constant="add")
    rows = []
    for i, c in enumerate(X_.columns):
        if c == "const": 
            continue
        try:
            v = variance_inflation_factor(X_.values, i)
            rows.append({"feature": c, "VIF": float(v)})
        except Exception:
            rows.append({"feature": c, "VIF": np.nan})
    return pd.DataFrame(rows).sort_values("VIF", ascending=False)

def _criar_interacao(df: pd.DataFrame, lab_a: Optional[str], lab_b: Optional[str]) -> Tuple[pd.DataFrame, Optional[str]]:
    """Cria coluna de interação (se A e B forem válidos). 
       - num×num -> produto
       - se houver categóricas -> string combinada que será one-hot depois
    """
    if not lab_a or not lab_b or lab_a == lab_b:
        return df, None
    col_a = resolve_feature(lab_a, df)
    col_b = resolve_feature(lab_b, df)
    if (col_a is None) or (col_b is None):
        return df, None

    inter_name = f"{col_a}__x__{col_b}"
    df = df.copy()
    if pd.api.types.is_numeric_dtype(df[col_a]) and pd.api.types.is_numeric_dtype(df[col_b]):
        df[inter_name] = pd.to_numeric(df[col_a], errors="coerce") * pd.to_numeric(df[col_b], errors="coerce")
    else:
        df[inter_name] = df[col_a].astype(str) + "__x__" + df[col_b].astype(str)
    return df, inter_name

def ajustar_regressao(
    df: pd.DataFrame,
    target_col: str,
    labels_escolhidas: List[str],
    modelo: str,
    alpha: float,
    log_target: bool,
    test_size: float,
    inter_a_label: Optional[str] = None,
    inter_b_label: Optional[str] = None
):
    try:
        if target_col not in df.columns:
            return _msg_err("Alvo não encontrado."), None, None, pd.DataFrame(), pd.DataFrame(), "", pd.DataFrame(), ""

        # Resolve 3 colunas reais a partir das etiquetas/aliases
        feats = []
        for lab in (labels_escolhidas or []):
            col = resolve_feature(lab, df)
            if col and col not in feats:
                feats.append(col)
        if len(feats) != 3:
            return _msg_warn("Selecione exatamente 3 características válidas."), None, None, pd.DataFrame(), pd.DataFrame(), "", pd.DataFrame(), ""

        # Interação (opcional)
        df2, inter_col = _criar_interacao(df, inter_a_label, inter_b_label)
        if inter_col is not None:
            feats = feats + [inter_col]

        # Define y (com opção de log)
        y = pd.to_numeric(df2[target_col], errors="coerce")
        mask = y.notna()
        X = df2.loc[mask, feats].copy()
        y = y.loc[mask]
        if log_target:
            y = np.log1p(y)

        # Tipagem para o ColumnTransformer
        num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]

        # OneHot compatível com várias versões do sklearn
        try:
            ohe = OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=0.02,
                sparse_output=False
            )
        except TypeError:
            try:
                ohe = OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    sparse=False
                )
            except TypeError:
                ohe = OneHotEncoder(
                    handle_unknown="ignore",
                    sparse=False
                )

        pre = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", ohe, cat_cols),
            ],
            remainder="drop",
        )

        if modelo == "OLS":
            mdl = LinearRegression()
        elif modelo == "Ridge":
            mdl = Ridge(alpha=alpha, random_state=42)
        elif modelo == "Lasso":
            mdl = Lasso(alpha=alpha, random_state=42, max_iter=10000)
        else:
            mdl = HuberRegressor()

        pipe = Pipeline(steps=[("pre", pre), ("model", mdl)])

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=float(test_size), random_state=42
        )
        pipe.fit(X_train, y_train)

        y_pred_tr = pipe.predict(X_train)
        y_pred_te = pipe.predict(X_test)

        rmse = lambda a, b: float(np.sqrt(mean_squared_error(a, b)))

        summary = pd.DataFrame([{
            "Modelo": modelo,
            "alpha": float(alpha),
            "log_target": bool(log_target),
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "R2_train": float(r2_score(y_train, y_pred_tr)),
            "R2_test": float(r2_score(y_test, y_pred_te)),
            "RMSE_train": rmse(y_train, y_pred_tr),
            "RMSE_test": rmse(y_test, y_pred_te),
            "MAE_train": float(mean_absolute_error(y_train, y_pred_tr)),
            "MAE_test": float(mean_absolute_error(y_test, y_pred_te)),
        }])

        # Gráficos diagnósticos
        resid = y_test - y_pred_te

        fig_res = plt.figure(figsize=(5.5, 4.2))
        plt.scatter(y_pred_te, resid)
        plt.axhline(0, linestyle="--")
        plt.xlabel("Ajustados (teste)"); plt.ylabel("Resíduos")
        plt.title("Resíduos vs Ajustados (teste)")
        res_np = _fig_to_numpy(fig_res)

        # QQ-plot (agora com ax explícito)
        fig_qq = plt.figure(figsize=(5.0, 5.0))
        ax = fig_qq.add_subplot(111)
        sm.ProbPlot(resid).qqplot(line="45", ax=ax)
        ax.set_title("Q-Q Plot dos Resíduos (teste)")
        qq_np = _fig_to_numpy(fig_qq)

        # Breusch-Pagan, Durbin-Watson, Shapiro
        try:
            X_test_tr = pipe.named_steps["pre"].transform(X_test)
            X_test_tr_sm = sm.add_constant(X_test_tr, has_constant="add")
            bp_lm, bp_lmp, bp_f, bp_fp = het_breuschpagan(resid, X_test_tr_sm)
            bp_val = float(bp_lmp)
        except Exception:
            bp_val = float("nan")

        try:
            dw_val = float(sm.stats.stattools.durbin_watson(resid))
        except Exception:
            dw_val = float("nan")

        try:
            sh_w, sh_p = stats.shapiro(resid)
            sh_v = float(sh_p)
        except Exception:
            sh_v = float("nan")

        # Acrescenta diagnóstico estendido ao summary
        summary["BP_pvalue"] = bp_val
        summary["DW"] = dw_val
        summary["Shapiro_pvalue"] = sh_v

        # ---------- summary "bonito" p/ a UI ----------
        summary_view = summary.copy()
        ren = {
            "Modelo": "Modelo",
            "alpha": "alpha",
            "log_target": "log(1+alvo)",
            "n_train": "n treino",
            "n_test": "n teste",
            "R2_train": "R² (treino)",
            "R2_test": "R² (teste)",
            "RMSE_train": "RMSE (treino)",
            "RMSE_test": "RMSE (teste)",
            "MAE_train": "MAE (treino)",
            "MAE_test": "MAE (teste)",
            "BP_pvalue": "Breusch–Pagan p",
            "DW": "Durbin–Watson",
            "Shapiro_pvalue": "Shapiro p"
        }
        summary_view = summary_view.rename(columns=ren)[list(ren.values())]
        for c in ["R² (treino)", "R² (teste)", "Durbin–Watson", "Shapiro p", "Breusch–Pagan p"]:
            summary_view[c] = summary_view[c].map(lambda v: _fmt_metric(v, 3))
        for c in ["RMSE (treino)", "RMSE (teste)", "MAE (treino)", "MAE (teste)"]:
            summary_view[c] = summary_view[c].map(lambda v: _fmt_num_pt(v, 2))
        if log_target:
            obs = pd.DataFrame([{
                "Modelo": "Obs.:",
                "alpha": "",
                "log(1+alvo)": "True",
                "n treino": "",
                "n teste": "",
                "R² (treino)": "",
                "R² (teste)": "",
                "RMSE (treino)": "RMSE/MAE em log(1+Y)",
                "RMSE (teste)": "RMSE/MAE em log(1+Y)",
                "MAE (treino)": "",
                "MAE (teste)": "",
                "Breusch–Pagan p": "",
                "Durbin–Watson": "",
                "Shapiro p": ""
            }])
            summary_view = pd.concat([summary_view, obs], ignore_index=True)

        # VIF (só numéricas) — versão de exibição
        try:
            if len(num_cols) >= 2:
                X_train_num = pipe.named_steps["pre"].named_transformers_["num"].transform(X_train[num_cols])
                vif_df = _compute_vif(pd.DataFrame(X_train_num, columns=[f"NUM::{c}" for c in num_cols]))
            else:
                vif_df = pd.DataFrame({"feature": [], "VIF": []})
        except Exception:
            vif_df = pd.DataFrame({"feature": [], "VIF": []})
        vif_view = vif_df.copy()
        if not vif_view.empty:
            vif_view["Variável"] = vif_view["feature"].map(lambda s: _prettify_feature_name(s, []))
            vif_view["VIF"] = vif_view["VIF"].map(lambda v: _round_float(v, 3))
            vif_view = vif_view[["Variável", "VIF"]]

        # Coeficientes (no espaço transformado) — legíveis e top-k
        coef_rows = []
        try:
            mdl_f = pipe.named_steps["model"]
            out_cols = []
            if len(num_cols):
                out_cols += [f"NUM::{c}" for c in num_cols]
            if len(cat_cols):
                oh_names = pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(cat_cols)
                out_cols += list(oh_names)
            if hasattr(mdl_f, "coef_"):
                for name, val in zip(out_cols, mdl_f.coef_):
                    coef_rows.append({"feature": name, "coef": float(val)})
        except Exception:
            pass

        coef_df = pd.DataFrame(coef_rows)
        if not coef_df.empty:
            coef_df["Variável"] = coef_df["feature"].map(lambda s: _prettify_feature_name(s, cat_cols))
            coef_df["Coeficiente"] = coef_df["coef"].map(lambda v: _round_float(v, 6))
            coef_view = coef_df.sort_values("coef", key=lambda s: s.abs(), ascending=False)[
                ["Variável", "Coeficiente"]
            ].head(25).reset_index(drop=True)
        else:
            coef_view = pd.DataFrame(columns=["Variável", "Coeficiente"])

        # Interpretação curta
        dicas = []
        if summary.loc[0, "R2_test"] < 0.5:
            dicas.append("• R² baixo em teste: inclua variáveis mais informativas e/ou transforme variáveis.")
        if not math.isnan(summary.loc[0, "BP_pvalue"]) and summary.loc[0, "BP_pvalue"] < 0.05:
            dicas.append("• Heterocedasticidade: tente log(1+alvo) e/ou modelo robusto (Huber).")
        if not math.isnan(summary.loc[0, "Shapiro_pvalue"]) and summary.loc[0, "Shapiro_pvalue"] < 0.05:
            dicas.append("• Resíduos não-normais: avalie outliers/transformações.")
        interp = [
            "### Interpretação (resumo)",
            f"- Modelo: **{modelo}** | alpha={summary.loc[0,'alpha']:.3f} | log_target={bool(summary.loc[0,'log_target'])}",
            f"- R² treino/teste: **{summary.loc[0,'R2_train']:.3f} / {summary.loc[0,'R2_test']:.3f}**",
            f"- RMSE treino/teste: **{_fmt_num_pt(summary.loc[0,'RMSE_train'])} / {_fmt_num_pt(summary.loc[0,'RMSE_test'])}**",
            f"- MAE treino/teste: **{_fmt_num_pt(summary.loc[0,'MAE_train'])} / {_fmt_num_pt(summary.loc[0,'MAE_test'])}**",
            f"- Breusch-Pagan p: **{summary.loc[0,'BP_pvalue']:.4f}** | Durbin-Watson: **{summary.loc[0,'DW']:.3f}** | Shapiro p: **{summary.loc[0,'Shapiro_pvalue']:.4f}**",
        ]
        if dicas:
            interp.append("**Recomendações**")
            interp.extend(dicas)
        if log_target:
            interp.append("*Obs.: coeficientes no espaço log(1+Y) sugerem impactos percentuais aproximados.*")
            interp.append("*Métricas de erro (RMSE/MAE) estão no espaço log(1+Y).*")
        interp_md = "\n".join(interp)

        # Significância da interação (num×num; categóricas se repartem em dummies)
        inter_sig_md = ""
        try:
            if inter_col is not None:
                X_train_tr = pipe.named_steps["pre"].transform(X_train)
                X_train_tr = sm.add_constant(X_train_tr, has_constant="add")
                y_train_np = np.asarray(y_train, dtype=float)

                out_cols = []
                if len(num_cols):
                    out_cols += [f"NUM::{c}" for c in num_cols]
                if len(cat_cols):
                    oh_names = pipe.named_steps["pre"].named_transformers_["cat"].get_feature_names_out(cat_cols)
                    out_cols += list(oh_names)

                ols_res = sm.OLS(y_train_np, X_train_tr).fit()

                p_line = None
                if inter_col in num_cols:
                    term_name = f"NUM::{inter_col}"
                    if term_name in out_cols:
                        j = out_cols.index(term_name)
                        p_line = float(ols_res.pvalues[j+1])  # +1 pela constante

                if p_line is not None:
                    inter_sig_md = f"**Interação** `{inter_a_label} × {inter_b_label}` → p-valor (treino): **{p_line:.4g}**"
                else:
                    inter_sig_md = ("**Interação** criada, porém envolve categóricas; a significância individual "
                                    "se reparte em vários dummies. Compare o ajuste com/sem interação (R²/RMSE) "
                                    "ou utilize um teste conjunto.")
        except Exception:
            inter_sig_md = ""

        return "", res_np, qq_np, summary_view, vif_view, interp_md, coef_view, inter_sig_md

    except Exception as e:
        return _msg_err(f"Erro na regressão: {e}\n{traceback.format_exc()}"), None, None, pd.DataFrame(), pd.DataFrame(), "", pd.DataFrame(), ""

# --------------------------
# PRESETS — originais + novos focados em predição
# --------------------------

PRESETS = {
    # originais
    "A – Bairro / Estilo da Casa / Tipo de Telhado": [
        "Bairro", "Estilo da Casa", "Tipo de Telhado"
    ],
    "B – Aquecimento / Elétrica / Ar Condicionado Central": [
        "Aquecimento", "Elétrica", "Ar Condicionado Central"
    ],
    "C – Ano de Construção (Q1..Q4) / Ano de Reforma (Q1..Q4) / Condição Geral": [
        "Ano de Construção (Q1..Q4)", "Ano de Reforma (Q1..Q4)", "Condição Geral"
    ],

    # novos
    "D – Área Habitável / Qualidade Geral / Garagem (carros)": [
        "Área Habitável (solo, ft²)", "Qualidade Geral", "Garagem (carros)"
    ],
    "E – Área 1º Andar / Banheiros completos / Condição Geral": [
        "Área 1º Andar (ft²)", "Banheiros completos (solo)", "Condição Geral"
    ],
    "F – Bairro / Área Habitável / Qualidade Geral": [
        "Bairro", "Área Habitável (solo, ft²)", "Qualidade Geral"
    ],
    "G – Regressão clássica (Área Habitável / Banheiros completos / Quartos)": [
        "Área Habitável (solo, ft²)", "Banheiros completos (solo)", "Quartos (solo)"
    ],
}

def validar_features(df: pd.DataFrame, labels: List[str]) -> Tuple[List[str], List[str]]:
    ok, faltando = [], []
    for lab in labels:
        if resolve_feature(lab, df) is not None:
            ok.append(lab)
        else:
            faltando.append(lab)
    return ok, faltando

# --------------------------
# CALLBACKS UI
# --------------------------

def ui_run(arquivo, modelo, alpha, log_target, test_size, chosen_tags, inter_a_label, inter_b_label):
    df, msg = carregar_dados(arquivo)
    empty_df = pd.DataFrame()
    none_img = None
    empty_txt = ""

    if df is None:
        return (msg, empty_txt, none_img, none_img, empty_df, empty_df, none_img, empty_df, empty_txt)

    target_col = detectar_target(df)
    if target_col is None:
        return (_msg_err("Não encontrei a coluna alvo (ex.: 'SalePrice' ou 'Preço de Venda')."),
                empty_txt, none_img, none_img, empty_df, empty_df, none_img, empty_df, empty_txt)

    # EDA do alvo
    resumo_alvo, hist_np = eda_alvo(df, target_col)
    status = (msg + "\n\n" + resumo_alvo) if msg else resumo_alvo

    selected = list(chosen_tags or [])
    selected_ok, faltando = validar_features(df, selected)
    if faltando:
        status += "\n\n" + _msg_warn(f"As seguintes características não foram encontradas na base: {', '.join(faltando)}")

    # Ajuste da regressão (exige 3)
    if len(selected_ok) == 3:
        err, img_res, img_qq, tab_summary, tab_vif, interp_md, coef_df, inter_sig_md = ajustar_regressao(
            df, target_col, selected_ok, str(modelo), float(alpha), bool(log_target), float(test_size),
            inter_a_label, inter_b_label
        )
        if err:
            status += "\n\n" + err
        return (status, interp_md, hist_np, img_res, tab_summary, tab_vif, img_qq, coef_df, inter_sig_md)

    else:
        status += "\n\n" + _msg_warn("Selecione **exatamente 3** características para rodar a regressão.")
        return (status, empty_txt, hist_np, none_img, empty_df, empty_df, none_img, empty_df, empty_txt)

def on_tags_change(selected_list):
    n = 0 if selected_list is None else len(selected_list)
    return gr.update(interactive=(n == 3))

def _empty_outputs_pack():
    empty_df = pd.DataFrame()
    none_img = None
    empty_txt = ""
    # status_md, interp_md, img_hist, img_res, out_sum, out_vif, img_qq, out_coef, inter_sig
    return (empty_txt, empty_txt, none_img, none_img, empty_df, empty_df, none_img, empty_df, empty_txt)

def on_preset_change_and_maybe_run(
    preset_key, df_tag_labels, auto,  # controles da UI
    arquivo, modelo, alpha, log_target, test_size, inter_a_label, inter_b_label
):
    # selecionar as 3 etiquetas do preset
    chosen_display = PRESETS.get(preset_key, [])
    chosen_display = [x for x in chosen_display if x in df_tag_labels]

    tags_state = gr.update(value=chosen_display, choices=df_tag_labels)
    btn_state  = gr.update(interactive=(len(chosen_display) == 3))

    # se auto-run e temos 3 etiquetas válidas -> roda ui_run com essas etiquetas
    if auto and len(chosen_display) == 3:
        status_md, interp_md, img_hist, img_res, out_sum, out_vif, img_qq, out_coef, inter_sig = ui_run(
            arquivo, modelo, alpha, log_target, test_size, chosen_display, inter_a_label, inter_b_label
        )
        return (tags_state, btn_state,
                status_md, interp_md, img_hist, img_res, out_sum, out_vif, img_qq, out_coef, inter_sig)

    # senão, apenas atualiza seleção e deixa outputs vazios
    return (tags_state, btn_state, *_empty_outputs_pack())

def ui_clear():
    empty_df = pd.DataFrame()
    none_img = None
    empty_txt = ""
    return (
        empty_txt,   # status_md
        empty_txt,   # interp_md
        none_img,    # img_hist
        none_img,    # img_res
        empty_df,    # out_sum
        empty_df,    # out_vif
        none_img,    # img_qq
        empty_df,    # out_coef
        empty_txt,   # inter_sig
        gr.update(interactive=False),  # btn
        gr.update(value=[]),           # tags
        gr.update(value=None),         # preset
        gr.update(value=None),         # inter_a
        gr.update(value=None)          # inter_b
    )

# --------------------------
# UI — Blocks (mesmo padrão do anovaimob)
# --------------------------

with gr.Blocks(title="REGRESSÃO — Ames Housing (UnB/PPCA)", css=CUSTOM_CSS) as demo:
    # Logos/id visual preservados
    with gr.Column():
        if _file_or_none(ASSETS["top_logo"]):
            gr.Image(value=ASSETS["top_logo"], show_download_button=False, interactive=False, label="", height=140)
        if _file_or_none(ASSETS["ppca_logo"]):
            gr.Image(value=ASSETS["ppca_logo"], show_download_button=False, interactive=False, label="", height=60)

    gr.Markdown(HEADER_MD)

    with gr.Row():
        with gr.Column(scale=1):
            arquivo = gr.File(label="Envie o CSV (opcional; se data/ames*.csv existir, carrega automático)")

            modelo = gr.Radio(
                label="Modelo de Regressão",
                choices=["OLS", "Ridge", "Lasso", "Robusto"],
                value="OLS"
            )
            alpha = gr.Slider(0.01, 50.0, value=1.0, step=0.01, label="alpha (Ridge/Lasso)")
            # ▼ log marcado por padrão
            log_target = gr.Checkbox(value=True, label="Aplicar log(1+alvo)")
            test_size = gr.Slider(0.10, 0.40, value=0.25, step=0.05, label="Teste (%)")

            auto_run = gr.Checkbox(value=True, label="Rodar automaticamente ao escolher preset")

            preset = gr.Radio(
                label="Situações pré-definidas",
                choices=list(PRESETS.keys()),
                value=None
            )
            tags = gr.CheckboxGroup(
                label="Características (escolha exatamente 3)",
                choices=list(FEATURE_ALIASES.keys()),
                value=[]
            )

            # ▼▼▼ Interação — A/B ▼▼▼
            inter_a = gr.Dropdown(
                label="Interação — A (opcional)",
                choices=list(FEATURE_ALIASES.keys()),
                value=None
            )
            inter_b = gr.Dropdown(
                label="Interação — B (opcional)",
                choices=list(FEATURE_ALIASES.keys()),
                value=None
            )

            with gr.Row():
                btn = gr.Button("RODAR", variant="primary", interactive=False)
                btn_clear = gr.Button("Limpar", variant="secondary")

        with gr.Column(scale=2):
            status_md = gr.Markdown()
            interp_md = gr.Markdown()

            gr.Markdown("### EDA do alvo (Preço de venda / SalePrice)")
            img_hist = gr.Image(type="numpy", label="Histograma do alvo",
                                interactive=False, show_download_button=False)

            gr.Markdown("---")
            gr.Markdown("## Diagnóstico do ajuste")
            with gr.Row():
                img_res = gr.Image(type="numpy", label="Resíduos vs Ajustados (teste)",
                                   interactive=False, show_download_button=False)
                img_qq  = gr.Image(type="numpy", label="Q-Q Plot (teste)",
                                   interactive=False, show_download_button=False)
            with gr.Row():
                out_sum = gr.Dataframe(label="Resumo de Métricas", wrap=True)
                out_vif = gr.Dataframe(label="VIF (numéricas)", wrap=True)

            # ▼▼▼ Coeficientes e significância da interação ▼▼▼
            out_coef = gr.Dataframe(label="Coeficientes (no espaço transformado) — Top 25", wrap=True)
            inter_sig = gr.Markdown()

    # Clique do botão principal
    btn.click(
        fn=ui_run,
        inputs=[arquivo, modelo, alpha, log_target, test_size, tags, inter_a, inter_b],
        outputs=[status_md, interp_md, img_hist, img_res, out_sum, out_vif, img_qq, out_coef, inter_sig]
    )

    # Habilita/desabilita o botão quando o usuário muda as tags
    tags.change(fn=on_tags_change, inputs=[tags], outputs=[btn])

    # Aplicar preset: troca seleção de 'tags' e já define o estado do botão
    preset.change(
        fn=on_preset_change_and_maybe_run,
        inputs=[
            preset,
            gr.State(list(FEATURE_ALIASES.keys())),
            auto_run,              # <— novo
            arquivo, modelo, alpha, log_target, test_size,
            inter_a, inter_b
        ],
        outputs=[
            tags, btn,             # atualiza seleção e estado do botão
            status_md, interp_md,  # (se auto-run) preenche resultados
            img_hist, img_res, out_sum, out_vif, img_qq, out_coef, inter_sig
        ]
    )

    # Botão para limpar tudo
    btn_clear.click(
        fn=ui_clear,
        inputs=None,
        outputs=[status_md, interp_md, img_hist, img_res, out_sum, out_vif, img_qq, out_coef, inter_sig, btn, tags, preset, inter_a, inter_b]
    )

    gr.Markdown(FOOTER_MD)

# --------------------------
# LAUNCH
# --------------------------
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
