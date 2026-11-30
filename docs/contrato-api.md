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
  "classificacao": "normal",
  "provisorio": true,
  "versao_modelo": "placeholder-v1",
  "confianca": null,
  "mensagem": "Resposta provisória para teste de integração. Não utilizar para decisão clínica."
}
```

Todos os campos são obrigatórios. `classificacao` admite somente `normal`,
`atencao` e `urgente`. `provisorio` é booleano. `versao_modelo` e `mensagem` são
strings não vazias. `confianca` é um número finito em [0, 1] ou `null`, inclusive
quando o modelo real não produzir uma probabilidade calibrada.

A implementação atual retorna sempre `normal`, não usa palavras-chave e não
analisa achados clínicos. `normal` aqui é um valor de demonstração do schema.
Ao integrar o modelo, usar `provisorio: false`, identificar sua versão e documentar
o mapeamento entre rótulos de treinamento e o enum. Os critérios clínicos dos
rótulos não são definidos pelo simulador.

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

Rotas inexistentes e métodos não permitidos usam os erros HTTP padrão do framework
(`404`/`405`). Não há autenticação, persistência, retry ou streaming implementado.

## Endpoints auxiliares

- `GET /health`: `{"status":"ok","version":"0.1.0"}`. Verifica processo vivo;
  ainda não verifica readiness do modelo definitivo.
- `GET /docs`: Swagger UI interativa (assets externos podem exigir internet).
- `GET /openapi.json`: schema gerado pela aplicação.

## Compatibilidade e testes

Preservar URL, campos, tipos, regras de entrada e enum durante a integração.
Não transformar a API em outra aplicação nem remover `provisorio` quando o modelo
for integrado. Mudanças incompatíveis exigem nova versão da rota e alinhamento
entre integrantes. O frontend/consumidor deve verificar `provisorio` antes de
interpretar a classificação.

`tests/test_api.py` substitui a dependência do predictor por um modelo fictício
que retorna cada classe. Esse teste comprova compatibilidade HTTP, não qualidade
clínica, calibração ou acurácia de um modelo real.
