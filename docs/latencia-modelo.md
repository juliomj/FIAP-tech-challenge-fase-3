# Medição de latência com o modelo real

## Escopo

Mede o caminho HTTP completo da API com o modelo carregado do artefato
`models/urgency_model.npz`: validação, limpeza do texto, TF-IDF, classificador,
mapeamento para urgência e serialização. Usa payloads sintéticos. **Não avalia
qualidade clínica nem acurácia**, que estão em `docs/reports/model_report.md`, e não
mede cold start. O registro anterior, com o simulador, está em
[latencia-inicial.md](latencia-inicial.md) e não é comparável com este.

## Metodologia

- Endpoint: `POST /v1/predict`. Três cenários, cada um com 20 requisições de
  aquecimento excluídas e 200 requisições medidas:

  | Cenário  | Caracteres | Corpo JSON (bytes) |
  | --- | ---: | ---: |
  | `curto`  | 120 | 132 |
  | `tipico` | 1.500 | 1.512 |
  | `limite` | 20.000 (máximo do contrato) | 20.012 |

- O texto é uma frase médica sintética em inglês repetida até o tamanho do cenário,
  com termos do vocabulário do modelo para exercitar a inferência. O tamanho
  `tipico` é uma referência; confirme-o com o comprimento real dos resumos do dataset.
- Cada resposta é validada fora do intervalo cronometrado: campos exatos do contrato,
  `provisorio: false`, `versao_modelo` igual à de `/ready`, classe dentro do enum e
  mensagem que **não** seja a do texto sem termos conhecidos. Qualquer divergência conta
  como falha, e o script termina com erro.
- Tempo de parede no cliente com `perf_counter_ns()`; percentis por **nearest-rank**,
  calculados só sobre sucessos.
- `--concurrency 1` (padrão): requisições sequenciais, uma conexão. Com
  `--concurrency N`, N threads com uma conexão cada; o relatório inclui a vazão
  (`throughput_rps`). Threads do cliente Python também competem entre si, então a vazão
  medida pode ser limitada pelo cliente.
- Um worker Uvicorn, sem `--reload`.

## O que o relatório registra

Versão do modelo (`model_version`) e tamanho do artefato (`artifact_bytes`), commit,
plataforma, CPUs e versões do cliente, parâmetros da medição e, por cenário: tamanho do
payload, sucessos, falhas, distribuição de classes retornadas, tempo total, vazão,
estatísticas de latência e as amostras brutas.

## CI

O job `Docker e medição da infraestrutura` constrói a imagem com o artefato gerado no
job `model`, valida a API e executa duas medições: sequencial e com 4 threads. O artefato
`infrastructure-latency` contém:

- `docker-ci-modelo.json` e `docker-ci-modelo-c4.json`;
- `docker-ci-modelo-environment.txt`: versões do Docker, imagem, CPU, memória do runner e
  um `docker stats` do container após a medição (uso de memória do worker com o modelo).

Os artefatos do Actions expiram. Copie os arquivos relevantes para `docs/benchmarks/`
para preservá-los, como foi feito na etapa 1.

## Como reproduzir

Gere o artefato (`python -m model.prepare_data` e `python -m model.train_model`), inicie
a API sem reload e execute em outro terminal:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
python scripts/smoke.py
python scripts/benchmark.py --environment "Execucao local; 1 worker; sem reload" --output docs/benchmarks/modelo-local.json
python scripts/benchmark.py --concurrency 4 --samples 1000 --environment "Execucao local; 1 worker; 4 threads" --output docs/benchmarks/modelo-local-c4.json
```

Para Docker, use `docker compose up --build -d` com o artefato já em `models/`.

## Resultados

### Execução local observada

Data: **06/12/2026, 21:58:53 (America/Sao_Paulo)**, equivalente a `2026-12-07T00:58:53Z`
(sequencial; a rodada com 4 threads começou 2 s depois). Fontes completas, com as
amostras brutas: `benchmarks/modelo-local.json` e `benchmarks/modelo-local-c4.json`.

Código medido: `e249e5508c81190284e2deb7a0eb07a9c7b282ab`. Modelo
`linear_svc_calibrated-536adc675fea`, artefato de 4.830.775 bytes (cerca de 4,6 MiB).
Cliente e API em loopback (`http://127.0.0.1:8000`), Linux
`7.0.0-44-generic` com 8 CPUs lógicas, Python 3.11.18 e HTTPX 0.29.0; um worker Uvicorn
sem `--reload`. Modelo de CPU, RAM e versão do Uvicorn não foram coletados. 200
requisições medidas por cenário (e 20 de aquecimento), 1.200 no total nas duas rodadas, **0
falhas**. Todas as respostas foram `urgente`, esperado para o texto sintético sobre
câncer de mama.

Tempos em milissegundos. **Concorrência 1** (sequencial):

| Cenário | Min | Média | p50 | p95 | p99 | Máx | Vazão (req/s) | Duração (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| curto | 0,9880 | 1,2592 | 1,1569 | 1,8853 | 2,7237 | 3,0922 | 769,7 | 0,26 |
| tipico | 1,2537 | 1,6632 | 1,5698 | 2,3073 | 2,6583 | 2,9210 | 586,9 | 0,34 |
| limite | 4,9390 | 5,8133 | 5,7481 | 6,6212 | 7,0128 | 8,4023 | 170,7 | 1,17 |

**Concorrência 4** (4 threads no cliente, um worker no servidor):

| Cenário | Min | Média | p50 | p95 | p99 | Máx | Vazão (req/s) | Duração (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| curto | 1,0674 | 3,1869 | 3,1306 | 4,2689 | 5,4511 | 6,8316 | 1179,4 | 0,17 |
| tipico | 1,5354 | 4,9182 | 4,6029 | 7,4207 | 8,7405 | 11,8377 | 775,0 | 0,26 |
| limite | 6,1671 | 20,9269 | 20,5459 | 28,9162 | 31,6596 | 37,4483 | 187,0 | 1,07 |

### Leitura dos resultados

- **Custo cresce com o tamanho do texto:** a mediana sequencial vai de 1,16 ms (120
  caracteres) a 1,57 ms (1.500) e 5,75 ms (20.000, o limite do contrato), cerca de 5 vezes
  mais no extremo. Não houve profiling; o crescimento é compatível com o custo de processar
  o texto (limpeza, tokenização e n-gramas) em Python, que aumenta com o tamanho.
- **Um worker satura:** com 4 threads, a vazão sobe 53% (`curto`) e 32% (`tipico`), mas só
  9,6% no `limite` (170,7 para 187,0 req/s), enquanto a latência mediana por requisição
  fica 2,7, 2,9 e 3,6 vezes maior. Isso é compatível com um processo que executa trabalho
  de CPU em Python e não escala com threads. Para aumentar a vazão, o caminho natural é
  mais workers (processos), cada um com sua cópia do modelo; a memória por worker deve ser
  medida (o job de CI registra um `docker stats` do container).
- **Limite da medição no cenário `curto`:** com requisições tão rápidas, o próprio cliente
  Python (threads compartilhando o GIL) pode limitar a vazão medida.
- **Estabilidade:** as rodadas duraram de 0,17 a 1,2 s, então a vazão é apenas indicativa.
  Com 200 amostras, o p99 é o segundo maior valor observado. Para estimativas de vazão mais
  estáveis, use `--samples` maior na rodada concorrente (o CI usa 1.000).
- **Comparação:** não é comparável com o registro da etapa 1 (simulador, host Windows
  diferente); o simulador não executava limpeza, TF-IDF nem classificador.

### Docker no CI

Ainda não registrado. Preencha com os valores do artefato `infrastructure-latency` da
primeira execução do CI com o modelo real (`docker-ci-modelo.json` e
`docker-ci-modelo-c4.json`), incluindo commit, versão do modelo e o `docker stats` de
memória do container.

## Limitações

- O runner do CI é compartilhado e seus recursos variam; loopback não inclui TLS,
  proxy, rede real, autenticação nem carga de pico.
- Cold start e tempo até `/ready` não são medidos.
- Todos os cenários classificam como `urgente` (o texto é sobre câncer); o custo de
  inferência de outras classes não foi medido separadamente.
- Os payloads são sintéticos; textos reais podem ter distribuição de termos diferente. O
  caminho de texto sem termos conhecidos não é medido.
- Cada worker mantém sua própria cópia do modelo. Defina o número de workers e o limite
  de concorrência a partir da memória observada por worker e de testes de carga com o
  artefato real, no ambiente de produção.
- Não compare tempos de hosts diferentes, nem de execução nativa e em Docker, como
  avaliação de otimização.
