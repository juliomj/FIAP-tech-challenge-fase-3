# Contrato de inferência — v1

## Requisição

`POST /v1/predict` com `Content-Type: application/json`.

```json
{"texto": "Texto sintético de um laudo."}
```

`texto` é obrigatório, estritamente string, com 1 a 20.000 caracteres após remoção
de espaços, tabulações e quebras de linha das extremidades. Não há coerção de
números, booleanos, arrays ou objetos. A contagem é de caracteres Unicode, não
bytes. Não há mínimo de palavras ou validação semântica nesta etapa. Campos extras
são rejeitados. Limite de caracteres não é limite de tamanho do corpo HTTP; um
limite de bytes deverá ser definido na camada de entrada antes da exposição pública.

## Resposta 200

```json
{
  "classificacao": "urgente",
  "provisorio": false,
  "versao_modelo": "logistic_regression-33b88f6440e6",
  "confianca": null,
  "mensagem": "Categoria prevista: neoplasms; a urgência é derivada dessa categoria por regra do projeto. Modelo experimental; não utilizar para decisão clínica."
}
```

Todos os campos são obrigatórios. `classificacao` admite somente `normal`,
`atencao` e `urgente`. `provisorio` é booleano. `versao_modelo` e `mensagem` são
strings não vazias. `confianca` é um número finito em [0, 1] ou `null`, inclusive
quando o modelo real não produzir uma probabilidade calibrada.

`versao_modelo` identifica o artefato: `<família>-<12 primeiros caracteres do SHA-256 do
conteúdo>`, portanto muda sempre que os pesos, o vocabulário ou o mapeamento mudam.
`provisorio` é `false` para o modelo real; `true` identifica apenas o simulador, que
continua disponível somente para testes de contrato.

`confianca` só é preenchida quando o modelo escolhido tem probabilidade calibrada
(hoje, o `LinearSVC` com calibração sigmoide); nesse caso é a probabilidade da
urgência retornada, somando as probabilidades das categorias que mapeiam para ela.
Para os demais modelos é `null`. Probabilidades não calibradas não são expostas.

A classificação é obtida em duas etapas: o modelo prevê a categoria clínica
(`condition_label`, 5 classes) e a urgência é derivada dela por um mapeamento
explícito gravado no artefato (por nome, nunca pela ordem numérica dos rótulos). A
definição, a justificativa e as limitações desse mapeamento estão no README (seção
Dataset). A urgência não tem verdade de campo: ela mede fidelidade ao mapeamento, não
gravidade clínica.

Texto válido, mas sem nenhum termo conhecido pelo modelo (por exemplo `"a"` ou um laudo
em outro idioma), não tem como ser analisado. A resposta é `200` com a urgência de
cautela configurável (`UNRECOGNIZED_TEXT_URGENCY`, padrão `atencao`), `confianca: null`
e uma `mensagem` que informa que o conteúdo não foi analisado. A regra de entrada (1 a
20.000 caracteres) não muda.

## Resposta 422

Exemplo para `{"texto": " "}`:

```json
{
  "detail": "Entrada inválida.",
  "errors": [
    {
      "loc": ["body", "texto"],
      "msg": "String should have at least 1 character",
      "type": "string_too_short"
    }
  ]
}
```

Os erros incluem localização, mensagem e tipo, sem ecoar o `input` recebido.
As mensagens técnicas vêm do validador e podem mudar em atualizações; clientes
devem se orientar pelo status e pela estrutura, não pelo texto literal de `msg`.
Corpo ausente, JSON malformado e conteúdo que não é um objeto válido também
retornam `422`. A ordem dos erros não faz parte do contrato.

## Resposta 500

```json
{
  "detail": "Erro interno ao processar a solicitação.",
  "errors": []
}
```

Uma falha inesperada não é convertida em classificação `normal`. O texto do laudo
e detalhes de exceção não são enviados ao cliente. A aplicação registra apenas
o tipo da falha. Na integração real, revisar também logs das bibliotecas do modelo
e do servidor; não registrar texto clínico nas exceções.

## Resposta 503

```json
{
  "detail": "Serviço temporariamente indisponível.",
  "errors": []
}
```

Retornada por `POST /v1/predict` quando o artefato do modelo não foi carregado
(ausente, corrompido, incompatível ou reprovado no auto-teste). A aplicação sobe mesmo
assim, para que `GET /ready` informe o estado; a falha de carregamento é registrada uma
única vez e não é repetida a cada requisição. Não há texto clínico na resposta nem nos logs.

Rotas inexistentes e métodos não permitidos usam os erros HTTP padrão do framework
(`404`/`405`). Não há autenticação, persistência, retry ou streaming implementado.

## Endpoints auxiliares

- `GET /health`: `{"status":"ok","version":"0.1.0"}`. Verifica apenas se o processo
  está vivo (liveness).
- `GET /ready`: readiness do modelo. `200` com `{"status":"ready","versao_modelo":"..."}`
  quando o modelo está carregado e passou no auto-teste; `503` com
  `{"status":"unavailable","versao_modelo":null}` caso contrário. O carregamento ocorre
  no startup, uma vez por processo; cada worker mantém sua própria cópia do modelo.
- `GET /docs`: Swagger UI interativa (assets externos podem exigir internet).
- `GET /openapi.json`: schema gerado pela aplicação.

## Artefato do modelo

O modelo é lido de `MODEL_ARTIFACT_PATH` (padrão `models/urgency_model.npz`). O
artefato é autocontido: traz os passos de limpeza do texto, o vocabulário TF-IDF, os
pesos, as classes, o mapeamento categoria -> urgência e um auto-teste. A aplicação
depende apenas desse arquivo (e de numpy), não do código de treinamento, e verifica o
hash de integridade e o auto-teste no carregamento. O formato é lido sem `pickle`.

## Compatibilidade e testes

Preservar URL, campos, tipos, regras de entrada e enum durante a integração.
Não transformar a API em outra aplicação nem remover `provisorio` quando o modelo
for integrado. Mudanças incompatíveis exigem nova versão da rota e alinhamento
entre integrantes. O frontend/consumidor deve verificar `provisorio` antes de
interpretar a classificação. O status `503` e o endpoint `/ready` são acréscimos
compatíveis: nenhuma resposta ou regra existente mudou de forma.

- `tests/test_api.py`: testes de contrato HTTP com o simulador (`PlaceholderPredictor`)
  injetado pela fixture `application`, isolados de qualquer artefato real. Comprovam
  compatibilidade HTTP, não qualidade clínica, calibração ou acurácia.
- `tests/test_model_artifact.py`: carregamento, paridade com o scikit-learn, limpeza
  idêntica à do treino, integridade, auto-teste, entradas inválidas, texto longo,
  negação, concorrência e determinismo do artefato (modelos sintéticos controlados).
- `tests/test_model_integration.py`: API com o modelo real carregado de artefatos
  sintéticos: contrato da resposta, classes dentro do enum, exemplos representativos,
  entradas inválidas, falhas de carregamento e ausência de texto em respostas e logs.
- `tests/test_real_artifact.py`: sanidade do artefato treinado de verdade
  (ignorado quando o arquivo não existe).

Os testes com artefatos sintéticos não medem a qualidade do modelo treinado com o dataset
real; essa avaliação está em `docs/reports/model_report.md`.
