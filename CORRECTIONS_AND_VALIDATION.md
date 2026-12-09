# VibratoScope 2.0.2 — Correções e validação numérica

> As correções da versão 2.1.0 estão descritas em `CORRECTIONS_2_1_0.md`.

Este pacote parte integralmente do ZIP fornecido pelo autor. As alterações foram limitadas aos problemas de implementação confirmados por inspeção do código e por testes com sinais sintéticos de referência conhecida.

## Arquivos modificados

### `core.py`
- Refinamento parabólico subamostral dos tempos de picos e vales.
- Propagação dos tempos refinados até `compute_cycle_parameters()`, impedindo que a GUI e os CSVs voltem a calcular o rate com índices inteiros da grade de 100 Hz.
- Medição de HoE/rHE nos tempos refinados, usando o contorno `raw` por padrão e o contorno `filtered` apenas quando explicitamente solicitado.
- Preservação da assinatura de retorno anterior de `detect_vibrato_cycles()`, para manter compatibilidade com a GUI.
- Inclusão nos resultados ciclo a ciclo dos tempos refinados dos dois extremos e da indicação `subsample_refined`.

### `utils.py`
- A grade de reamostragem agora tem passo exatamente igual a `1 / new_sr`, sem o pequeno desvio produzido por `numpy.linspace` quando a duração não é múltipla exata do passo.
- Remoção do fator multiplicativo não convencional aplicado ao Sample Entropy genérico. O retorno agora é o SampEn convencional `-log(A/B)`.
- Inclusão de funções compartilhadas e protegidas para refinamento parabólico de extremos e avaliação local do contorno.

### `regularity.py`
- Grade temporal exatamente uniforme.
- Refinamento subamostral de picos e vales na extração de ciclos completos.
- Rate, extent, jitter e shimmer passam a usar os extremos refinados, reduzindo a irregularidade artificial causada exclusivamente pela grade de 100 Hz.

### `research_profile.py`
- Grade temporal exatamente uniforme.
- Refinamento subamostral dos extremos usados no rate, HoE e rHE.
- Construção dos envelopes superior/inferior e da linha média pretendida com tempos e valores refinados.

### `vibrato_dynamics.py`
- Grade temporal exatamente uniforme.
- Substituição do estimador padrão de referência baseado em mediana móvel por uma referência passa-baixa de fase zero. O modo antigo permanece disponível quando `reference_method="rolling_median"` é solicitado explicitamente.
- Compensação da resposta de amplitude conhecida da cadeia passa-baixa/rejeição de referência, passa-banda com `filtfilt` e suavização Savitzky-Golay.
- O `Dynamic Extent` deixa de variar artificialmente com o rate em senoides de amplitude constante.
- Aumento do fechamento de pequenas lacunas internas de 50 para 80 ms, evitando fragmentação espúria em sinais periódicos estáveis.

### `vibrato_modulation_shape.py`
- Interpolação dos ciclos diretamente no domínio de fase, evitando que senoides rápidas pareçam não sinusoidais por terem poucas amostras por ciclo.
- Uso do contorno residual sem drift para a forma do ciclo e assimetria, preservando harmônicos de forma que seriam removidos pelo passa-banda estreito. O contorno passa-banda continua sendo usado para o espectro de modulação dominante.
- Senoides rápidas permanecem `sinusoidal_like`; formas triangulares/assimétricas deixam de ser artificialmente convertidas em senoides.

### `gui_pyside6_fixed.py`
- Correção do fallback harmônico: o contorno em Hz continua sendo dividido pelo número do harmônico para recuperar F0, mas o contorno em cents não é mais dividido. A profundidade de modulação em cents é invariável ao número harmônico.
- Versão interna atualizada para 2.0.2.

### `pitch.py`
- Correção do alinhamento do Harmonic Product Spectrum. O bin candidato `k` passa a ser combinado com `2k`, `3k`, etc., em vez de repetir aproximadamente o mesmo bin por interpolação incorreta.

### `sfeeds.py`
- O tempo de cada frame agora é calculado a partir dos limites reais do frame extraído. Isso corrige o tempo do último frame quando ele é acrescentado fora da grade regular para alcançar o final do áudio.

### `spectrogram.py`
- O espectrograma STFT não é mais truncado antes de `specshow`, o que fazia o eixo de frequências ser inferido com um FFT diferente.
- O espectrograma Mel usa corretamente o eixo Mel em Hz.
- A opção CQT agora calcula uma CQT real, em vez de exibir uma STFT com o nome de CQT.

### `audio_recorder.py`
- Eixo temporal corrigido para `sample_index / sample_rate`.
- Visualização em dB corrigida para magnitude em dBFS, de `-range` a `0 dBFS`, sem multiplicação pelo sinal da forma de onda.

### `splash.py`, `run.py` e `version.txt`
- Identificação de versão alinhada para 2.0.2.

## Arquivos deliberadamente não alterados

Não foram feitas mudanças metodológicas em `filters.py`, `vibrato_complexity.py`, `vibrato_integrated_regularity.py`, `vibrato_source_filter_amfm.py` ou `vibrato_advanced_options.py`. Esses módulos compilam e recebem os resultados corrigidos dos módulos anteriores. O módulo experimental Source-filter AM/FM continua explicitamente experimental e não foi redefinido sem uma validação específica do seu modelo acústico.

A implementação de múltiplas ROIs do ZIP fornecido já analisa cada ROI separadamente e calcula a síntese final a partir dos resultados por ROI. Por isso, não foi alterada.

## Validação executada

O arquivo `tests/validation_suite.py` executa oito testes numéricos reproduzíveis:

1. passo exato da grade de 100 Hz;
2. rate e half-extent do fluxo principal em senoides de 4, 6, 8 e 9 Hz, em várias fases iniciais;
3. ausência de jitter artificial relevante no módulo de regularidade;
4. rate e HoE do Research Profile;
5. invariância do Dynamic Extent para senoides de 2,5 a 14 Hz com half-extent conhecido de 100 cents;
6. classificação de senoides rápidas como `sinusoidal_like`;
7. preservação de forma não sinusoidal para onda triangular;
8. alinhamento do HPS em sinais harmônicos conhecidos.

Resultado final da validação:

```text
PASS: test_uniform_grid
PASS: test_core_subsample_rate_and_extent
PASS: test_regularity_no_grid_jitter
PASS: test_research_profile_rate
PASS: test_dynamic_extent_rate_invariance
PASS: test_modulation_shape_fast_sine
PASS: test_modulation_shape_non_sinusoidal
PASS: test_hps_alignment
All 8 numerical validation checks passed.
```

Os valores detalhados estão em `VALIDATION_RESULTS.csv`.

## Verificações adicionais

- Todos os arquivos Python passaram em `python -m py_compile *.py`.
- O teste numérico foi executado diretamente sobre os arquivos incluídos neste pacote.
- A interface PySide6 não pôde ser aberta graficamente no ambiente de validação porque a biblioteca PySide6 não está instalada nele. A sintaxe e as integrações estáticas da GUI foram verificadas, mas o pacote deve ainda ser aberto no computador de desenvolvimento antes da publicação da nova versão.
