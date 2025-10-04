---
title: Regrelinemob
emoji: 🏆
colorFrom: yellow
colorTo: blue
sdk: gradio
sdk_version: 5.49.0
app_file: app.py
pinned: false
---

# REGRESSÃO — Ames Housing (EN/PT) · PPCA/UnB

App Gradio para modelagem do **Preço de Venda** (Ames Housing) com:
- **Seleção de 3 características** ou **presets A/B/C**;
- Modelos **OLS / Ridge / Lasso / Robusto (Huber)**;
- **Diagnósticos**: Shapiro (normalidade), Breusch–Pagan (homocedasticidade), Durbin–Watson (autocorrelação), **VIF**;
- **Interação** entre 2 características e checagem de **significância** (num×num).

## Como usar
1) **Dados**  
   - Faça upload de um CSV, **ou** coloque um arquivo em `data/` com um destes nomes:  
     `ames.csv`, `AmesHousing.csv`, `ames_traduzido.csv`.  
   - O app detecta a coluna alvo entre: `SalePrice`, `Preço de Venda` (e variações).  
   - Se houver `YearBuilt` / `Ano de Construção` e `YearRemodAdd` / `Ano de Reforma`, o app cria `YearBuilt_Q` e `YearRemodAdd_Q`.

2) **Seleção de variáveis**  
   - Escolha **exatamente 3** etiquetas da lista **ou** selecione um **preset (A/B/C)**.  
   - (Opcional) escolha **Interação — A/B** (ex.: *Qualidade Geral* × *Área Habitável*).

3) **Modelo e parâmetros**  
   - **Modelo**: OLS, Ridge, Lasso, Robusto (Huber).  
   - **alpha** (Ridge/Lasso), **log(1+alvo)** e **Teste (%)**.  
   - Clique **RODAR**.

4) **Leitura dos resultados**  
   - **Resumo de Métricas**: R² (treino/teste), RMSE, MAE.  
   - **Diagnósticos**: Shapiro (p), Breusch–Pagan (p), Durbin–Watson, **VIF** (numéricas).  
   - **Coeficientes**: no espaço transformado do pipeline (com One-Hot/Padronização).  
     - Se marcou **log(1+alvo)**, os coeficientes aproximam **efeitos percentuais**.  
   - **Interação**: p-valor (se num×num). Para interações com categóricas, a significância se distribui entre várias dummies — compare **com/sem** interação nas métricas.

## Presets (etiquetas em PT)
- **A**: Bairro · Estilo da Casa · Tipo de Telhado
- **B**: Aquecimento · Elétrica · Ar Condicionado Central
- **C**: Ano de Construção (Q1..Q4) · Ano de Reforma (Q1..Q4) · Condição Geral

## Dúvidas comuns
- **Nada acontece ao clicar RODAR?**  
  Verifique: (1) 3 etiquetas selecionadas; (2) app encontrou o CSV; (3) as **etiquetas** existem na base via **aliases**.  
- **Preset escolhido e mesmo assim não roda?**  
  Significa que uma das etiquetas do preset **não mapeou** para nenhuma coluna no seu CSV (nomes diferentes). Edite `FEATURE_ALIASES` para incluir seu cabeçalho PT.


Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
