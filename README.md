# Segmentação semântica de lavouras cafeeiras no Sudoeste Mineiro

TCC de Ciência da Computação, IFSULDEMINAS – Campus Muzambinho. O estudo avalia a U-Mamba em imagens Sentinel-2 da Região Geográfica Imediata de Guaxupé (MG), com a U-Net como referência comparativa.

## Downloads dos resultados

Os [pacotes de pesos, históricos, métricas e mapas](https://github.com/oguel/tcc-umamba/releases/tag/resultados-tcc-2026-v1) estão publicados em uma versão de resultados. Consulte o [catálogo do acervo](docs/ACERVO_RESULTADOS.md) para escolher o arquivo, identificar o conteúdo e o protocolo correspondente. Os anexos da versão são distintos dos ZIPs automáticos de código do GitHub.

## Qual execução consultar

| Etapa | Entrada ou código | Evidência a conferir |
|---|---|---|
| Base principal | Recortes Sentinel-2 de 512 × 512, deslocamento de 300 pixels, com máscaras Emater-MG. Os dados de entrada não são redistribuídos; consulte [disponibilidade e requisitos](docs/REPRODUCAO.md#1-o-que-está-disponível). | 206 pares na RGI, com 89 para treino, 20 para validação, 20 para teste e 77 excluídos. |
| Treinamento inicial | [Notebook 13 na revisão usada](notebooks/13_kaggle_training.ipynb) | Os pesos selecionados foram das épocas 79 (U-Net) e 87 (U-Mamba). |
| Teste espacial com máscaras | [Notebook 14](notebooks/14_evaluate_locked_test.ipynb) e [revisão executada](https://github.com/oguel/tcc-umamba/tree/afd587d856835aea0f7c0eafb5d065a9fd598969) | IoU de café de 74,89% (U-Net) e 71,11% (U-Mamba). Os resultados estão na monografia; o antigo pacote 03 foi retirado por incluir máscaras. |
| Extensão até 300 épocas | [Pacote 02 com as duas redes até 300 épocas](https://github.com/oguel/tcc-umamba/releases/download/resultados-tcc-2026-v1/02_continuacao_ate_300_epocas.zip) | Curvas e máximos na validação. O teste espacial usou os pesos das épocas 79 e 87. |
| Aplicação em 2024 | [Notebook 15 na revisão usada](notebooks/15_infer_new_sentinel.ipynb) | Previsões exploratórias sem máscaras contemporâneas. Consultar o pacote 04 da release. |

Para reproduzir com os dados de entrada correspondentes, selecione a revisão da etapa, use cópias dos dados no Kaggle e confira os identificadores da divisão e dos pesos no protocolo antes de executar. A U-Mamba requer Linux, GPU CUDA e o ambiente indicado pelo notebook. O Apêndice A da monografia identifica os backups, as versões executadas e os resultados correspondentes.

Consulte o [roteiro de reprodução](docs/REPRODUCAO.md), que inclui as entradas de Monte Belo (16) e continuação até 300 épocas (19), os requisitos e as revisões de cada etapa.

## Conferir resultados sem GPU

Os históricos públicos e os registros do pacote 06 permitem consultar os resultados sem GPU. O [conferidor histórico](scripts/conferir_resultados_publicados.py) foi escrito para a composição anterior das releases e exige o pacote 03, que não é mais distribuído. Não se deve usar `--baixar` esperando obter esse pacote; o procedimento antigo não funciona integralmente apenas com os anexos atuais. Consulte as [limitações de conferência](docs/REPRODUCAO.md#2-conferir-os-números-sem-gpu).

## Materiais anteriores

O MapBiomas foi examinado como referência na etapa exploratória: classe café da Coleção 9, ano cartográfico 2023, resolução nativa de 30 m. A exportação para uma grade de 10 m não criou novos detalhes. A inspeção visual mostrou diferenças nas bordas e nas áreas de transição dos cafezais e motivou a adoção das máscaras da Emater-MG no treinamento supervisionado. Não foi realizada comparação quantitativa que demonstrasse menor acurácia do MapBiomas. O [notebook histórico de máscaras](https://github.com/oguel/tcc-umamba/blob/df37706849aec4a9f67a7ae8d413a49b9ca58f89/notebooks/02_gee_reference_masks.ipynb) documenta a preparação exploratória; a figura de inspeção está apresentada na monografia.

Os [notebooks 00–12 de setembro](https://github.com/oguel/tcc-umamba/tree/df37706849aec4a9f67a7ae8d413a49b9ca58f89/notebooks) documentam a preparação exploratória, incluindo o MapBiomas, e os primeiros testes técnicos. Os guias [Kaggle](docs/KAGGLE.md) e [protocolo inicial](docs/PROTOCOLO_DEFINITIVO_RGI.md) descrevem a preparação anterior às execuções registradas acima. Consulte os notebooks das revisões indicadas para os experimentos da monografia.

As imagens e máscaras fornecidas pela Emater-MG não são redistribuídas neste repositório. Os pacotes 03, 07, 08 e 09 foram retirados das releases. Permanecem publicados os pacotes 01, 02, 04, 05 e 06. A repetição integral dos experimentos exige dispor dos dados originais; os códigos e registros públicos não os substituem. Imagens de origem Sentinel-2 e máscaras de referência fornecidas pela Emater-MG. Código sob licença MIT.

A [release de documentação](https://github.com/oguel/tcc-umamba/releases/tag/reproducao-tcc-2026-v2) registra a retirada dos anexos; não fornece a base principal nem a base histórica.

O [diagrama corrigido da U-Mamba](docs/figuras/figura_04_umamba_corrigida.svg) e seu [gerador](scripts/gerar_figura_umamba.py) acompanham a revisão descritiva de dezembro de 2026. Consulte o [índice atual](docs/acervo/INDICE_EVIDENCIAS_MONOGRAFIA.csv) para distinguir materiais corrigidos das versões históricas preservadas nos ZIPs.
