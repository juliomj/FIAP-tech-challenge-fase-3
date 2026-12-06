# Relatório do modelo

Modelo selecionado: **linear_svc_calibrated** (`{"clf__estimator__C": 0.5}`)
Treino: 7488 amostras | Teste: 1797 amostras

## Seleção por validação cruzada (5 folds, métrica `f1_macro`, somente treino)

```
                model                best_params  cv_f1_macro_mean  cv_f1_macro_std
linear_svc_calibrated {"clf__estimator__C": 0.5}          0.756828         0.006620
  logistic_regression             {"clf__C": 10}          0.752069         0.005003
        complement_nb        {"clf__alpha": 0.3}          0.736853         0.009073
```

## Desempenho no teste: `condition_label` (5 classes)

Acurácia: 0.780

| classe | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| neoplasms | 0.851 | 0.845 | 0.848 | 465 |
| digestive system diseases | 0.789 | 0.720 | 0.753 | 161 |
| nervous system diseases | 0.749 | 0.680 | 0.713 | 241 |
| cardiovascular diseases | 0.853 | 0.837 | 0.845 | 423 |
| general pathological conditions | 0.677 | 0.740 | 0.707 | 507 |
| macro avg | 0.784 | 0.765 | 0.773 | 1797 |
| weighted avg | 0.783 | 0.780 | 0.781 | 1797 |

| real \ previsto | neoplasms | digestive system diseases | nervous system diseases | cardiovascular diseases | general pathological conditions |
|---|---:|---:|---:|---:|---:|
| neoplasms | 393 | 9 | 9 | 4 | 50 |
| digestive system diseases | 14 | 116 | 4 | 3 | 24 |
| nervous system diseases | 11 | 1 | 164 | 10 | 55 |
| cardiovascular diseases | 6 | 4 | 9 | 354 | 50 |
| general pathological conditions | 38 | 17 | 33 | 44 | 375 |

## Desempenho no teste: `urgencia` (3 níveis, derivada do label previsto)

Acurácia: 0.789

| classe | precision | recall | f1 | support |
|---|---:|---:|---:|---:|
| normal | 0.677 | 0.740 | 0.707 | 507 |
| atencao | 0.779 | 0.709 | 0.742 | 402 |
| urgente | 0.863 | 0.852 | 0.858 | 888 |
| macro avg | 0.773 | 0.767 | 0.769 | 1797 |
| weighted avg | 0.792 | 0.789 | 0.789 | 1797 |

| real \ previsto | normal | atencao | urgente |
|---|---:|---:|---:|
| normal | 375 | 50 | 82 |
| atencao | 79 | 285 | 38 |
| urgente | 100 | 31 | 757 |

## Baseline (classe majoritária)

- macro-F1 de `condition_label`: 0.088
- macro-F1 de `urgencia`: 0.147

## Limitações

1. **A urgência não tem verdade de campo.** `condition_label` descreve o assunto do resumo, não a gravidade. O mapeamento label -> urgência é uma regra assumida pelo projeto, sem validação clínica; as métricas de urgência medem fidelidade a essa regra.
2. **O alvo de urgência é função do label.** O erro de urgência é herdado do erro de classificação em 5 classes; confusões entre labels que mapeiam para o mesmo nível não geram erro de urgência.
3. **Domínio.** O modelo foi treinado em resumos de literatura científica em inglês, não em queixas de pacientes, prontuários ou texto de triagem.
4. **Rótulo único e ruidoso.** Resumos que tratam de mais de uma condição recebem uma única categoria, e a classe `general pathological conditions` é heterogênea e a maior do corpus.
5. **Modelo bag-of-words.** TF-IDF não captura contexto nem negação (por exemplo, "sem evidência de tumor").
6. **Assimetria de erros.** Prever `normal` para um texto `urgente` é o erro mais custoso; o recall da classe `urgente` deve ser acompanhado de perto.
7. **Uso.** Projeto acadêmico/experimental. A saída não deve ser usada para triagem, diagnóstico ou decisão clínica real.
