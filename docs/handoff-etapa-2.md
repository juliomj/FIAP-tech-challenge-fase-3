# Handoff para a etapa 2

## Ponto de partida

1. Clonar o repositório e seguir a instalação do README (Python 3.11).
2. Executar `python -m pytest` e as verificações Ruff.
3. Iniciar `python -m uvicorn app.main:app --reload` e abrir `/docs`.
4. Ler [o contrato](contrato-api.md) e consultar `app/schemas.py`.
5. Criar uma branch a partir de `main`, por exemplo `feat/etapa-2-modelo`.

## Responsabilidades dos módulos

| Local | Responsabilidade |
| --- | --- |
| `app/main.py` | Instância da aplicação, HTTP e tratamento de erros |
| `app/schemas.py` | Entrada/saída e enum `Urgencia` |
| `app/predictor.py` | Interface `Predictor`, simulador e factory `get_predictor` |
| `tests/` | Contrato, validações e testes de integração por dependência |
| `requirements.txt` | Dependências de execução, com versões fixadas |
| `requirements-dev.txt` | Ferramentas de teste, lint e medição |
| `.github/workflows/ci.yml` | Lint, testes, container e medição provisória |
| `docs/benchmarks/` | Amostras brutas e evidências da infraestrutura |

## Integração do modelo

Implementar uma classe que cumpra `Predictor.predict(texto: str) -> PredictResponse`.
Substituir a implementação retornada por `get_predictor`, preservando a injeção
de dependências. A factory atual possui cache por processo; o carregamento do
modelo real deve ser antecipado para o startup e verificado por readiness antes
de receber requisições. Não carregar/downloadar pesos a cada chamada.

Mapear as classes do modelo para `Urgencia.NORMAL`, `Urgencia.ATENCAO` e
`Urgencia.URGENTE`, nunca depender implicitamente da ordem numérica dos rótulos.
Retornar `provisorio=False`, versão reproduzível do artefato e `confianca=None`
quando não houver probabilidade calibrada. Manter os demais campos do contrato.

Testar também limite de tokens, truncamento, textos longos, negação, falhas de
carregamento e concorrência conforme o modelo escolhido. A API atual é síncrona e
usa o thread pool do framework; isso não garante que o modelo seja thread-safe.
Definir limites de concorrência e número de workers a partir de memória e testes
de carga. Cada worker tem sua própria cópia do modelo.

Os testes de contrato com predictor fictício devem continuar passando. Ao trocar
o default por um modelo real, isolar o simulador nos testes que o exercitam;
acrescentar testes de integração do modelo com artefatos controlados. Adaptar
`scripts/smoke.py` para a nova versão e retirar a medição específica do placeholder
do CI ativo, preservando os registros históricos desta etapa.

## Git, revisão e CI

```bash
git switch main
git pull --ff-only
git switch -c feat/etapa-2-modelo
```

Criar commits pequenos e abrir PR para `main`. Validar os jobs `Lint e testes` e
`Docker e medição da infraestrutura`, revisar alterações do contrato e só então
incorporar. O template de PR está em `.github/pull_request_template.md`.

A configuração de proteção de branch é externa ao código: em Settings → Branches
ou Rules → Rulesets, exigir PR e os checks do CI, impedir force push em `main` e
estabelecer revisão entre os integrantes. Conferir a política existente antes
de modificá-la.

## Escopo que permanece nas próximas etapas

Treinamento e avaliação clínica, dataset, calibração, modelo definitivo,
autenticação, implantação em nuvem e baseline oficial de desempenho não fazem
parte da etapa 1. Não existe dependência de um serviço de nuvem para desenvolver.

As medições de `placeholder-v1` avaliam somente a fundação HTTP/container e não
servem para calcular aceleração do modelo. A etapa 5 deve registrar a baseline do
modelo real em condições controladas e comparáveis.
