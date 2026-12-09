# Reprodução e conferência dos experimentos

Este roteiro é o complemento executável do Apêndice A da monografia. O estudo avalia a U-Mamba, na variante UMambaEnc 2D, e utiliza a U-Net como referência comparativa. Resultados históricos são preservados; esta documentação não anuncia novos treinamentos ou inferências.

## 1. O que está disponível

Baixe os anexos numerados da [release de resultados](https://github.com/oguel/tcc-umamba/releases/tag/resultados-tcc-2026-v1), seguindo o [catálogo de downloads](ACERVO_RESULTADOS.md). Os ZIPs automáticos chamados **Source code** não contêm os pesos e os resultados.

| Pacote | Etapa | O que permite consultar |
|---|---|---|
| 01 | Treinamento inicial | Históricos de 100 épocas, melhores pesos e estados finais das duas redes. |
| 02 | Continuação até 300 épocas | Históricos completos, melhores pesos de validação e registro da retomada. |
| 03 | Teste espacial | Matrizes de confusão, métricas, máscaras de referência do teste, probabilidades, previsões e painéis. |
| 04 | Mosaico regional de 2024 | Cenas de origem, cobertura, mapas e concordância entre as previsões. |
| 05 | Recorte de Monte Belo | Entrada de 512 × 512 pixels e produtos da aplicação exploratória. |
| 06 | Divisão e conferência | Atribuição dos 206 pares aos conjuntos e registros de conferência. |

**Base completa publicada:** o pacote 07 da [versão de reprodução](https://github.com/oguel/tcc-umamba/releases/tag/reproducao-tcc-2026-v2) fornece os 206 pares originais. O pacote 08 reúne as evidências e os códigos de recomposição; o 09 contém o ensaio histórico separado. Consulte o [catálogo](ACERVO_RESULTADOS.md#complemento-público-de-reprodução) e os hashes dessa versão. Extraia o pacote 07 antes de anexá-lo aos notebooks históricos, preservando as duas partes e a organização interna.

## 2. Conferir os números sem GPU

Pré-requisitos: Python 3.10 ou posterior e aproximadamente 200 MB para os pacotes 01, 02, 03 e 06. O conferidor usa somente a biblioteca padrão, não instala PyTorch, não extrai os arquivos e não carrega os pesos.

1. Baixe o código deste repositório e abra um terminal na pasta que contém `scripts/`.
2. Crie uma pasta chamada `pacotes` e coloque nela os quatro ZIPs indicados, com os nomes da release.
3. Execute:

```text
python scripts/conferir_resultados_publicados.py --pacotes pacotes
```

Para baixar automaticamente os anexos ausentes, use internet e acrescente `--baixar`:

```text
python scripts/conferir_resultados_publicados.py --pacotes pacotes --baixar
```

O conferidor valida os arquivos por SHA-256, identifica as redes pelos registros internos, verifica as sequências de épocas, encontra os máximos de IoU de validação e recalcula IoU, F1, precisão, sensibilidade e acurácia a partir das matrizes do teste. Também verifica as 206 identidades e as contagens 89/20/20/77 da divisão. Não depende dos nomes longos das pastas das execuções. Um arquivo ausente ou divergente interrompe a conferência com mensagem de erro; os arquivos existentes não são substituídos.

O resultado deve terminar com `verified: true`, apresentado em JSON. As melhores épocas devem ser 79 e 87 nas rodadas iniciais, e 103 e 275 nos históricos completos, para U-Net e U-Mamba, respectivamente. No teste por ocorrências de pixels, os IoUs arredondados são 74,89% e 71,11%. O sucesso verifica integridade e consistência aritmética; não valida os rótulos nem repete a inferência.

## 3. Dados necessários para executar as redes

As imagens são Sentinel-2 Level-2A, da quadrícula 23KLS. As máscaras de referência foram fornecidas pela Emater-MG. A base principal reúne quatro cenas: Cabo Verde, 05/07/2022; Guaxupé, 30/07/2022; Juruaia, 25/06/2022; Muzambinho e Nova Resende, 13/09/2023. Os identificadores completos estão no [catálogo público de cenas](acervo/CATALOGO_CENAS_BASE_PRINCIPAL.csv) e no pacote 08; as datas acima são de aquisição, não de processamento.

Cada par contém um recorte de 512 × 512 pixels e uma máscara alinhada. O deslocamento entre janelas é de 300 pixels. As imagens de origem têm dez bandas; o leitor seleciona as quatro primeiras, B02, B03, B04 e B08, em grade de 10 m. A máscara de referência tem uma banda: 1 = café, 0 = não café na área válida e 255 = ignorar. NoData e zeros inválidos da imagem são excluídos antes dos cálculos.

Para compatibilidade com o código histórico, preserve a organização original das duas partes do lote municipal. O identificador interno `Patches_P512_S300_NN` seleciona essa variante de recortes; não é uma classe de cobertura nem uma explicação do método. Não misture variantes alternativas. O leitor associa globalmente imagem e máscara por município/ano e nome do recorte, mesmo quando estão em partes diferentes. Os nomes de pasta são tratados pelo código; não é necessário digitá-los na monografia.

A divisão publicada usa 89 pares de treino, 20 de validação, 20 de teste e 77 excluídos. O teste contém dois recortes de Juruaia e dezoito de Nova Resende. A separação tem margem mínima de 1 km entre conjuntos, sem eliminar as sobreposições dentro de cada conjunto. Os identificadores da base e da divisão constam no manifesto do pacote 06 e são conferidos pelo código; não se deve substituí-los por hashes calculados sobre uma base diferente.

## 4. Executar cada etapa

Os notebooks abaixo estão na branch principal. Cada um seleciona a revisão histórica da sua etapa. Não substitua essa revisão pela versão mais recente apenas para contornar erros.

| Etapa | Notebook | Entradas adicionais | Saídas e alcance |
|---|---|---|---|
| Treinar U-Net ou U-Mamba | [13](../notebooks/13_kaggle_training.ipynb) | Base integral | Histórico de 100 épocas, melhores pesos e estado de retomada. Não usa o teste para selecionar pesos. |
| Repetir o teste espacial | [14](../notebooks/14_evaluate_locked_test.ipynb) | Base integral e pacote 01 | Conferência inicial; com execução habilitada, métricas, GeoTIFFs e painéis dos 20 recortes. |
| Aplicar ao mosaico de 2024 | [15](../notebooks/15_infer_new_sentinel.ipynb) | Pacote 01, internet e serviços de cenas | Mapas e relatórios exploratórios. Serviços externos podem mudar; consultar as cenas registradas no pacote 04. |
| Aplicar em Monte Belo | [16](../notebooks/16_patch512_monte_belo.ipynb) | Pacote 01, internet e serviços de cenas | Previsões em 512 × 512, sem estimativa de acurácia. A entrada arquivada está no pacote 05. |
| Continuar de 100 até 300 | [19](../notebooks/19_continuar_base_original_300.ipynb) | Base integral e pacote 01 completo | Mais 200 épocas por rede, mantendo a divisão e o estado anterior. Não realiza novo teste espacial. |

Ambiente registrado para as redes: Linux x86_64, Python 3.13.16, PyTorch 2.10.0+cu126, CUDA 12.6, mamba-ssm 2.3.2.post1 e GPU Tesla T4. O conferidor da seção 2 não precisa desse ambiente. Nos notebooks de execução, selecionar GPU, habilitar internet, anexar os insumos e executar as células na ordem. A U-Mamba precisa concluir o teste técnico CUDA de passagem, gradientes e atualização de pesos. Falhas nessa preparação não devem ser contornadas misturando versões.

O notebook 13 inicia com `START_TRAINING=False`; o 14, com `EXECUTAR_TESTE=False`. A conferência inicial deve terminar antes de habilitar a execução. Os históricos e estados de conclusão, e não apenas a ausência de erro em uma instalação, comprovam o fim da etapa. Preserve as saídas antigas e use novo diretório de resultado.

## 5. Versões e identidade dos resultados

| Etapa | Revisão histórica do código |
|---|---|
| Treinamento e continuação | `19d42d664ddf95114cff1115b8cf2ed71d4e4274` |
| Avaliação espacial | `afd587d856835aea0f7c0eafb5d065a9fd598969` |
| Aplicação regional de 2024 | `fce8437a03bacf9ee5f1712d8812951b0a53ff81` |
| Código de origem U-Mamba | `28459e33ca03769800dd35e23c6e62491d1925b5`, repositório bowang-lab/U-Mamba |

Os notebooks 16 e 19 preservam também os scripts auxiliares de suas execuções. As assinaturas dos arquivos publicados estão em `SHA256SUMS.txt`, na release, e a correspondência com os backups originais está no [manifesto do acervo](acervo/MANIFESTO_PUBLICADO.json).

O teste espacial e os produtos de 2024 usam os pesos das épocas 79 e 87. Os melhores pesos encontrados até 300 épocas, 103 e 275, foram comparados somente na validação. A continuação não é uma repetição independente com outra semente. Reexecutar o teste já conhecido não o transforma em novo teste cego.

O ensaio com dados históricos de 2016–2018 é separado do experimento principal e mudou a divisão e a validação. Seus 125 pares históricos preparados, código, divisão e resultados estão no pacote 09 da versão de reprodução. A divisão desse ensaio mudou e inclui recortes do teste principal no treino; não permite isolar causalmente o efeito de ampliar a base. As aplicações de 2024 não ampliaram a base de treino e não têm máscaras contemporâneas para medir acurácia. Uma nova GPU, versão de biblioteca ou sequência aleatória pode produzir diferenças numéricas; não se promete identidade de um novo treinamento.


## 6. Recompor evidências a partir da base publicada

Com Python e as dependências numpy, rasterio e matplotlib, mantenha os ZIPs 01–06 na pasta `pacotes` e o ZIP 07 intacto. Execute, a partir da raiz do repositório:

```text
python scripts/reproduzir_materiais_publicos.py --dados 07_base_principal_206_pares.zip --pacotes pacotes --saida evidencias_recalculadas
```

O programa recompõe geometria dos 206 recortes, composição das classes nos conjuntos, catálogo, distâncias e gráficos/tabelas a partir dos registros. Não treina nem executa inferência. O [índice atualizado no repositório](acervo/INDICE_EVIDENCIAS_MONOGRAFIA.csv) relaciona cada figura, tabela e quadro ao arquivo e à origem. O pacote 08 é um registro preservado da versão anterior; a Figura 4 corrigida deve ser consultada no repositório, conforme a seção 7 abaixo. As imagens finais arquivadas não devem ser confundidas com uma promessa de reprodução visual idêntica: os geradores originais das Figuras 1 e 2 não foram recuperados. O pacote 08 inclui ainda a recomposição do painel de Monte Belo a partir das previsões arquivadas; isso dispensa obter uma cena nova para consultar aquele painel.

As configurações antigas que mencionam MapBiomas pertencem ao histórico do código; o experimento principal usa o leitor de pares oficiais com máscaras Emater-MG, identificado no protocolo. A publicação não revalida essas referências nem inclui o levantamento vetorial bruto usado antes da preparação das entradas históricas.

## 7. Diagrama da U-Mamba corrigido em dezembro de 2026

A [Figura 4 atual, em SVG](figuras/figura_04_umamba_corrigida.svg) representa a implementação executada: etapa convolucional inicial separada; Mamba após os níveis 2 e 4 do codificador; duas concatenações, nos decodificadores de 64 × 64 e 128 × 128; ampliação final para 256 × 256 sem conexão de atalho. A versão anterior mostrava uma conexão adicional que não pertence a essa execução. A correção descreve os pesos preservados; não modifica a arquitetura executada, os pesos ou as métricas.

O [gerador autoral corrigido](../scripts/gerar_figura_umamba.py) produz PNG e SVG, sem treinar ou executar redes. Requer Python, Pillow e os arquivos de fonte Arial `arial.ttf` e `arialbd.ttf`:

```text
python scripts/gerar_figura_umamba.py --saida figuras_atualizadas --fontes C:/Windows/Fonts
```

Em outro sistema, forneça em `--fontes` a pasta que contém esses dois arquivos; as fontes não são redistribuídas. A fonte instalada e a versão de Pillow podem afetar a rasterização. O SVG publicado permite consultar o diagrama sem instalar o gerador. O pacote 08 não foi substituído e conserva sua assinatura de integridade original.
