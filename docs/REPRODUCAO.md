# Reprodução dos experimentos da monografia

As entradas abaixo ficam na branch principal para facilitar a importação. Cada notebook faz checkout de uma revisão imutável própria; a versão da interface do notebook e a versão do código executado não são necessariamente o mesmo commit.

| Etapa | Notebook | Revisão do código |
|---|---|---|
| Treinamento inicial | [13](../notebooks/13_kaggle_training.ipynb) | `19d42d664ddf95114cff1115b8cf2ed71d4e4274` |
| Avaliação espacial | [14](../notebooks/14_evaluate_locked_test.ipynb) | `afd587d856835aea0f7c0eafb5d065a9fd598969` |
| Mosaico Sentinel-2 de 2024 | [15](../notebooks/15_infer_new_sentinel.ipynb) | `fce8437a03bacf9ee5f1712d8812951b0a53ff81` |
| Monte Belo, entrada 512 × 512 | [16](../notebooks/16_patch512_monte_belo.ipynb) | `fce8437a03bacf9ee5f1712d8812951b0a53ff81` + script preservado na célula |
| Continuação da época 100 até 300 | [19](../notebooks/19_continuar_base_original_300.ipynb) | `19d42d664ddf95114cff1115b8cf2ed71d4e4274` + wrapper preservado |

## Consultar resultados sem executar redes

Baixe os anexos da [release](https://github.com/oguel/tcc-umamba/releases/tag/resultados-tcc-2026-v1), seguindo o [catálogo](ACERVO_RESULTADOS.md). Confira SHA-256 e nomes no manifesto. Históricos, configurações, relatórios e matrizes de confusão podem ser consultados sem CUDA. Não confunda os anexos com os ZIPs automáticos de código.

O pacote 01 contém os pesos selecionados nas épocas 79/87 e os estados finais da época 100. O pacote 02 contém a continuação até 300. Os produtos de teste e de 2024 utilizam os pesos 79/87; os melhores pesos de 103/275 foram analisados somente na validação.

## Entradas para uma repetição

1. GPU CUDA em Linux x86_64, internet e armazenamento disponível; versões registradas: Python 3.13.16, PyTorch 2.10.0+cu126, CUDA 12.6 e mamba-ssm 2.3.2.post1. O notebook prepara e confere o ambiente; uma instalação sem erros não basta para validar os dados.
2. Anexe como entrada o pacote `01_pesos_e_historicos_100_epocas.zip` ou as pastas extraídas. A detecção usa tamanho, SHA-256 e os hashes dos pesos, sem depender do nome antigo do ZIP. Os hashes esperados não foram relaxados.
3. Para treino ou avaliação espacial, obtenha a base integral com o autor/orientador. Use as duas partes de Municipios, variante `Patches_P512_S300_NN`; não some variantes dos mesmos recortes. Os GeoTIFFs originais têm dez bandas; o leitor seleciona B02, B03, B04 e B08. Preserve rótulos 0, 1 e 255 e os metadados.
4. Compare `dataset_fingerprint` e `split_sha256` aos protocolos antes de executar. O conjunto esperado contém 206 pares: 89 treino, 20 validação, 20 teste e 77 excluídos.
5. Preserve as saídas anteriores. O notebook 14 mantém `EXECUTAR_TESTE=False` por padrão; o notebook 13 mantém `START_TRAINING=False`. Ative somente para uma repetição deliberada. A reprodução não constitui uma nova avaliação cega: o teste já foi exposto.

Assinatura da base: `5a0f95d581f65ed1533caea509cdc04bc7d348b9ce36cf6d91181196328f58b0`.

Assinatura da divisão: `1d7327d89c0abc795364a9751223fbd6725d1d0997a080e9a07cc4d98cc02f72`.

## Correções da entrada de reprodução

A auditoria motivou a publicação dos notebooks finais na branch principal, a fixação da revisão de treinamento, o alinhamento da revisão regional ao relatório publicado e a aceitação do nome público do pacote 01. A continuação prepara explicitamente o runtime standalone antes de iniciar os modelos. Essas mudanças não alteram os scripts históricos, os dados, os pesos ou os resultados publicados.

Os notebooks 17/18 de ampliação da base constituem histórico exploratório separado, não a entrada da comparação principal. Não use seus conjuntos como substitutos da base principal.
