# Itape-MiniPrev — Guia Completo para IAs

> Leia este arquivo inteiro antes de alterar qualquer código. Ele resume a arquitetura, as regras obrigatórias, o que já está pronto, os testes ao vivo feitos nas APIs públicas e o que ainda está pendente.

---

## 1. Regras obrigatórias do projeto
- **Python somente com a biblioteca padrão** (stdlib). Sem `numpy`, `pandas`, `requests`, `bs4`, etc.
- **Meta de memória:** `< 50 MB` RAM (streaming linha a linha nos CSVs/gzip).
- **Trabalhe em etapas:** ao fim de cada etapa, rode os testes, mostre o resultado e **PARE** até o usuário aprovar.
- **Nunca invente** endpoint, variável de API, coordenada, cota de inundação ou dado. Teste/confira na documentação; se não achar, diga explicitamente.
- **Dado ausente** vira `null` / `""` / `"indisponível"` — **nunca** `0` nem `"Baixo"` nem `"normal"`.
- **Preserve:** fallback `N3 → N2 → cru (N1)`, gravação da previsão **crua** no `forecasts_log.csv`, compatibilidade com `bias_corrector.py` e `train_model.py`.
- **Aviso obrigatório** em painel CLI, site e API:
  `Experimental, não é alerta oficial. Defesa Civil 199, Bombeiros 193.`
- **Testes:** `unittest` com respostas simuladas, **sem rede**.
- **Fuso horário:** sempre fixo em São Paulo (`UTC-3`, `America/Sao_Paulo`), independente do fuso da máquina.

---

## 2. Mapa do repositório (`c:\Itape-MiniPrev`)

| Arquivo | Função |
|---|---|
| `forecaster.py` | Pipeline principal: ensemble de 6 modelos (Open-Meteo), pesos por MAE 14d, calibração Platt, fallback `N3 → N2 → cru`, índices Raio/Enchente/Neblina, rotação 7d + arquivo `.csv.gz` mensal, CLI `--rio`/`--fonte`, chuva em Pilar do Sul, geração de `last_snapshot.json` e API estática em `api/v1/` e `docs/api/v1/`. |
| `bias_corrector.py` | Nível 2: viés por `(bairro, período, faixa de antecedência)`. Lê `archive/forecasts_log_*.csv.gz` + `forecasts_log.csv` em streaming. |
| `train_model.py` | Nível 3: Ridge (resíduo temp.) + Logística (chuva), stdlib pura, split temporal 80/20. Lê `.csv.gz` + CSV ativo via `deque(maxlen=2000)`. Ainda usa `vila_rio_branco` como feature binária (a generalizar na Etapa 2). |
| `auto_learn.py` | Executa `bias_corrector.py` → `train_model.py` e registra em `auto_learn_log.csv`. |
| `collect_ciiagro.py` | Coletor CIIAGRO (`http://www.ciiagro.org.br/janeladofruticultor/estacao.php?id=29`), agrega leituras de 20 min por hora cheia em `ciiagro_hourly_log.csv`. |
| `collect_river.py` | Coletor oficial ANA HidroWebService v1 (`64065000` / Porto Velho) → `river_log.csv`. Exige segredos `ANA_IDENTIFICADOR` e `ANA_SENHA`. |
| `log_real.py` | CLI manual para registrar observações reais em `observations_log.csv`. |
| `server.py` | Servidor HTTP/API local (`/api/v1/...`, `POST /api/v1/observations`, jobs). |
| `index.html` / `docs/index.html` | Site público. Topo = informações simples para civis (aviso, resumo 24h, cards por bairro, Rio Itapetininga, mapa). Baixo = área técnica (meteograma spaghetti, status/pesos, CIIAGRO, tabela numérica). |
| `points.json` | Criado com apenas `centro` e `vila_rio_branco` (aguardando coordenadas dos outros 9 bairros). **Ainda não é lido por `forecaster.py`!** |
| `agendar.ps1` | Script Windows Task Scheduler: coleta **4x/dia** (`01h, 07h, 13h, 19h`) e auto aprendizado (`20h`). **Não está instalado localmente neste PC.** |
| `.github/workflows/coleta.yml` | Coleta de previsão **4x/dia** (`0 4 * * *`, `0 10 * * *`, `0 16 * * *`, `0 22 * * *` UTC). |
| `.github/workflows/aprendizado.yml` | Auto aprendizado diário às `20:00` BRT (`0 23 * * *` UTC). |
| `.github/workflows/coleta_ciiagro.yml` | Coleta CIIAGRO a cada 3h (`15 */3 * * *`). |
| `.github/workflows/coleta_rio.yml` | Coleta ANA 64065000 a cada 3h (`30 */3 * * *`). |
| `test_forecaster_stage1.py` | 9 testes da Etapa 1. |
| `test_disco_rio_aviso.py` | 7 testes de disco (7d + `.csv.gz`), Rio Itapetininga e aviso. |
| `test_collect_ciiagro.py` | 3 testes do coletor CIIAGRO. |
| `test_collect_river.py` | 3 testes do coletor ANA 64065000. |

**Rodar todos os testes (offline):**
```powershell
python -m unittest test_forecaster_stage1 test_disco_rio_aviso test_collect_ciiagro test_collect_river -v
```
Último resultado verificado: **`Ran 22 tests in 0.447s — OK`**.

---

## 3. O que JÁ está pronto e verificado

1. **Etapa 1 (bugs corrigidos e testados):**
   - Deduplicação por `(bairro, hora-alvo)` (menor antecedência) em `fit_calibration` e `ensemble_weights`.
   - `past_hours=24` na requisição Open-Meteo.
   - Falha total preserva `last_snapshot.json` e retorna exit code `1`; falha parcial marca `degraded: true` e `failed_locations` em `api/v1/health.json`.
   - Fuso fixo `SAO_PAULO_TZ` (`UTC-3`).
   - Neblina: vento e horário só pontuam com saturação (spread e umidade).
   - Anti-duplicação na mesma hora (`existing_run_keys`).
2. **Disco e arquivamento (medido no CSV real):**
   - Tamanho real medido: **`273,4 B/linha`** (`144.374 B / 528 linhas`); compressão **gzip `17,46x`**.
   - `forecasts_log.csv` mantém apenas os últimos **7 dias**. Linhas mais antigas vão para `archive/forecasts_log_YYYY-MM.csv.gz` por mês (nada é apagado).
   - Cada `.csv.gz` é regravado em `.tmp` (deduplicado por `run_timestamp, location_id, target_time`) e trocado atomicamente **antes** do `forecasts_log.csv.tmp` → `forecasts_log.csv`. Interrupção no meio não perde nem duplica linhas.
   - `iter_forecast_rows()` em `forecaster.py`, `bias_corrector.py` e `train_model.py` lê `.csv.gz` + CSV ativo em streaming.
   - Teto estimado a 4x/dia (7d ativos): 2 pontos ≈ `0,37 MB` ativo; 11 pontos ≈ `2,02 MB` ativo + `~0,5 MB/mês` em `.csv.gz` (bem abaixo de 20 MB).
3. **Agendamento:**
   - Previsão: **4x/dia** (`01:00, 07:00, 13:00, 19:00` BRT) em `coleta.yml` e `agendar.ps1`.
   - Auto aprendizado: **1x/dia** às `20:00` BRT em `aprendizado.yml` e `agendar.ps1`.
   - `auto_learn_log.csv` tem 1 registro (`2026-12-26T01:18`): `pairs_matched=0`, `dados_insuficientes` (N3 exige `>= 30` pares).
   - `observations_log.csv` tem apenas 1 linha manual (`2026-12-26T02:06,vila_rio_branco,23.0,0,,...`), **em `:06`, não `:00`**, portanto hoje não cruza com previsões horárias.
4. **Rio Itapetininga (base manual + chuva rio acima):**
   - `river_log.csv` (`data_hora,nivel_m,fonte`), entrada `python forecaster.py --rio 3.45 --fonte "Defesa Civil"`.
   - Sem leitura há `> 6h`: `"nível indisponível"` (`available: False`, nunca `"normal"`).
   - Tendência só com `>= 2` leituras nas últimas 24h (`|Δ| < 0,05 m` = `"estável"`, senão `"subindo"`/`"baixando"`; sem isso, `"indisponível"`).
   - Não define cota de inundação nem prevê hora de cheia.
   - `PILAR_DO_SUL_COORDS = (-23.8079, -47.7232)` ativo como **ponto de referência, não a bacia inteira** (`past_days=7`, Open-Meteo, `is_model_estimate: True`). Consulta real retornou: `24h=0.8 mm / 72h=2.6 mm / 7d=18.0 mm`.
5. **CIIAGRO (`estacao.php?id=29`):**
   - `responsabilidade.php`: sem restrição de uso/licença impeditiva; projeto Janela do Fruticultor (CNPq `574388/08-7`, CTH/DAEE, Etec Benedito Storani, FUNDAG, CODASP).
   - **Horário já é local `UTC-3`** (não converter!).
   - **Não confirmado** se `id=29` é a mesma `V0390` (HTML só exibe `Estação:Itapetininga`, sem código nem lat/lon).
   - Tabela HTML tem 5 colunas (valores inteiros; o gráfico JS embutido tem 2 casas decimais). Coletor valida layout estritamente e lança `LayoutChangedError` sem gravar se mudar.
   - Agrega leituras de 20 min por hora cheia (`YYYY-MM-DDTHH:00`): média temp./umidade, soma chuva, `hora_completa=sim` se `n >= 3` senão `nao`.
6. **Aviso e créditos:**
   - `"disclaimer"` presente em `last_snapshot.json`, `api/v1/health.json`, `status.json`, `forecasts/latest.json`, `locations/*.json`, `index.json`, painel CLI e `index.html`.
   - Créditos no rodapé: Open-Meteo, CIIAGRO / Janela do Fruticultor (IAC / CTH-DAEE), OpenStreetMap / Leaflet e link para `api/v1/index.json`.

---

## 4. Auditoria de APIs externas (TESTADAS ao vivo — não adivinhar!)

### A. SIBH v2 (SP Águas / DAEE) — **MELHOR FONTE GRATUITA E ATIVA (HTTP 200, sem chave, sem captcha)**
Descoberta em `github.com/dimasdecampos/monitora-rio/scripts/coletar.py`:
- Lista de estações (6.154): `GET https://cth.daee.sp.gov.br/sibh/api/v2/stations`
- Medições (máx. **10 estações por chamada**):
  ```text
  GET https://cth.daee.sp.gov.br/sibh/api/v2/measurements?station_prefix_ids[]=<id>&start_date=YYYY-MM-DDTHH:MM&end_date=YYYY-MM-DDTHH:MM
  ```
- Retorno JSON: `{"measurements": [{"station_prefix_id": ..., "date": "YYYY/MM/DD HH:MM", "value": ...}]}`.
- **Atenção:** horários vêm em **UTC** → **subtrair 3h** para `UTC-3`.

**Estações verificadas (teste real em `2026-12-26`: HTTP 200, 407 medições em 24h):**

#### Nível em Pilar do Sul — *NENHUMA é no leito principal do Rio Itapetininga!*
> **REGRA CRÍTICA:** mostrar SEMPRE como **"nível rio acima, em Pilar do Sul"**, **NUNCA** como nível em Itapetininga. Não somar nem comparar com a cota dos Tropeiros.

| ID | Prefixo | Nome | Dono | Sub-bacia no cadastro | Rio real | Último valor (24h) |
|---|---|---|---|---|---|---|
| `15186` | `64007000` | Pilar do Sul (PCH Jorda Flor Jusante) | ANA | Rio Itapetininga | **Rio Turvo** (afluente/formador) | `200` (24 leituras) |
| `35454` | `1000033` | Pilar do Sul (Captação Ribeirão- Montante) | SABESP | Rio Itapetininga | **Ribeirão do Pilar do Sul** (afluente) | `66261.8` cm (~662,62 m cota abs., 143 leituras) |
| `35456` | `1000034` | Pilar do Sul (Captação Ribeirão do Pilar do Sul - Jusante) | SABESP | Rio Itapetininga | **Ribeirão do Pilar do Sul** (afluente) | `66168` cm (~661,68 m cota abs., 143 leituras) |

#### Chuva em Itapetininga (CEMADEN via SIBH v2)
| ID | Prefixo | Bairro | UGRHI / Sub-bacia | Leituras (24h) |
|---|---|---|---|---|
| `1260` | `352230701A` | Centro | UGRHI 14 / Rio Itapetininga | 24 (`ok`) |
| `1526` | `352230703A` | Rio Branco | UGRHI 14 / Rio Itapetininga | 24 (`ok`) |
| `27093` | `352230702A` | Vila Belo Horizonte | UGRHI 14 / Rio Itapetininga | 24 (`ok`) |
| `1556` | `352230706A` | Conceição | UGRHI 14 / Rio Itapetininga | 23 (`ok`) |
| `9614` | `352230705A` | Bairro do Alto | **UGRHI 10 / Baixo Sorocaba (Tietê/Sorocaba — fora da bacia do Itapetininga!)** | 2 (atrasada desde `2026-12-25 17:30 BRT`) |

### B. Outras fontes testadas
- **INMET (`apitempo.inmet.gov.br`):** Itapetininga não tem automática ativa (`83776` desativada em 1970). Mais próximas operantes: `A715` São Miguel Arcanjo (`33,9 km`) e `A713` Iperó (`50,5 km`). `/estacoes/T` abre sem chave (HTTP 200); dados horários **exigem token gratuito** (HTTP 204 vazio sem token).
- **CEMADEN direto:** `mapainterativo.cemaden.gov.br` (HTTP 200), `getJson2.php?idestacao=352230701A` (`null`), `sws.cemaden.gov.br/.../pcds-dados-recentes?codibge=3522307` (HTTP 400). **Use SIBH v2 acima.**
- **CIIAGRO `www.ciiagro.sp.gov.br`:** certificado SSL expirado. Use `http://www.ciiagro.org.br/janeladofruticultor/estacao.php?id=29`.
- **SP Águas / SAISP web:** `https://hidrologia.spaguas.sp.gov.br/` (HTTP 200, posto `5E-006`/`64065000`), `https://www.saisp.br/` (HTTP 200). `sibh.daee.sp.gov.br/chuva_agora` recusou conexão.
- **ANA (`telemetriaws1.ana.gov.br` legado SOAP e `www.ana.gov.br/hidrowebservice` REST):** deram *read timeout* a partir desta máquina (e REST exige `ANA_IDENTIFICADOR`/`ANA_SENHA` via e-mail `hidro@ana.gov.br`).

---

## 5. O que falta fazer (pendente)

1. **Integrar SIBH v2** (`collect_sibh.py` + workflow + exibição no `index.html`) com os 8 IDs já testados — respeitando os rótulos `"nível rio acima, em Pilar do Sul"` (afluentes: Rio Turvo / Ribeirão do Pilar do Sul) e o aviso de bacia do `9614`.
2. **Etapa 2 (cidade inteira):**
   - Confirmar coordenadas (`lat`, `lon`, `tipo`, `area_alagada`) dos 9 candidatos restantes: Porto, Porto Velho, Vila Sotema, Pescaria, Alciati, Vila dos Pescadores, Curuça 2, Conceição, Morro do Alto.
   - Fazer `forecaster.py`, `train_model.py`, `bias_corrector.py`, `server.py` e `log_real.py` lerem `points.json`.
   - Tirar nomes fixos dos endpoints em `save_public_api()`.
   - Generalizar a feature `vila_rio_branco` do ML (ex.: `dlat_km, dlon_km` relativos ao Centro) e retreinar.
   - Agrupar pontos que caem na mesma célula do modelo para não repetir requisição HTTP e avisar no painel.
3. **Etapa 3 (potencial de supercélula):** níveis de pressão 925/850/700/500/400 hPa, `u/v`, altura AGL, cisalhamento 0–6 km, Bunkers **Hemisfério Sul** (left-mover), SRH 0–3 km (negativo no HS), por modelo antes de combinar.
4. **Etapa 4 (Rio Itapetininga):** cota de inundação oficial da Defesa Civil (usuário deve informar) e estimativa de tempo até cheia só quando houver eventos suficientes no histórico.
5. **Etapa 5 (medir e publicar):** ingestão de chuva medida (CEMADEN/SIBH v2) + painel de acertos (MAE temp., Brier chuva, acertos/falsos alarmes/perdidos).
6. **Observação de ambiente:** `git` não está instalado neste shell Windows. Rede externa é bloqueada no sandbox (precisa de `BypassSandbox: true` apenas para consultas reais).
