# Acervo dos resultados da monografia

Os pesos, históricos, métricas e produtos cartográficos estão disponíveis na [versão de resultados `resultados-tcc-2026-v1`](https://github.com/oguel/tcc-umamba/releases/tag/resultados-tcc-2026-v1). Os downloads abaixo são os anexos dessa versão; os arquivos automáticos **Source code** do GitHub contêm o código do repositório e não substituem estes pacotes.

## Downloads por etapa

| Arquivo | Tamanho | Conteúdo e vínculo com a monografia |
|---|---:|---|
| [01_pesos_e_historicos_100_epocas.zip](https://github.com/oguel/tcc-umamba/releases/download/resultados-tcc-2026-v1/01_pesos_e_historicos_100_epocas.zip) | 51,22 MiB | Pesos selecionados nas épocas 79 e 87, últimos estados da época 100, históricos, configurações e ambientes. São os pesos vinculados ao teste espacial e às aplicações de 2024. |
| [02_continuacao_ate_300_epocas.zip](https://github.com/oguel/tcc-umamba/releases/download/resultados-tcc-2026-v1/02_continuacao_ate_300_epocas.zip) | 51,38 MiB | Históricos completos até 300 épocas de U-Net e U-Mamba; melhores pesos de validação nas épocas 103 e 275. Não houve novo teste espacial desses pesos. |
| [04_aplicacao_sentinel2_rgi_2024.zip](https://github.com/oguel/tcc-umamba/releases/download/resultados-tcc-2026-v1/04_aplicacao_sentinel2_rgi_2024.zip) | 185,86 MiB | Mapas de probabilidades, classes, cobertura, origem das cenas e concordância entre redes. Sem máscaras contemporâneas para medir acurácia. |
| [05_aplicacao_monte_belo_512_2024.zip](https://github.com/oguel/tcc-umamba/releases/download/resultados-tcc-2026-v1/05_aplicacao_monte_belo_512_2024.zip) | 5,28 MiB | Entrada de 512 × 512 pixels, mapas, probabilidades, concordância e relatório. Execução separada do mosaico; sem referência contemporânea. |
| [06_manifestos_e_conferencia.zip](https://github.com/oguel/tcc-umamba/releases/download/resultados-tcc-2026-v1/06_manifestos_e_conferencia.zip) | 0,01 MiB | Manifesto da divisão e registros de conferência dos valores apresentados; não contém os GeoTIFFs de treinamento. |

Os pacotes 01, 02, 04 e 05 preservam integralmente os bytes dos backups recebidos; apenas o nome externo mudou. O pacote 02 é o backup completo: contém as duas redes até a época 300. O backup intermediário terminado em `_unet.zip`, que ainda continha somente 100 épocas da U-Mamba, não é necessário para consultar os resultados consolidados. Os arquivos originais continuam preservados no acervo do autor.

## Disponibilidade e verificação

Permanecem disponíveis os pacotes 01, 02, 04, 05 e 06. Os pacotes 03, 07, 08 e 09 foram retirados porque incluíam imagens, máscaras ou evidências associadas às bases que não serão redistribuídas.

O [manifesto atual](acervo/MANIFESTO_PUBLICADO.json) lista os cinco anexos disponíveis, os nomes originais e os hashes. Para conferir um ZIP no PowerShell: `Get-FileHash -Algorithm SHA256 .\01_pesos_e_historicos_100_epocas.zip`. Compare o resultado ao campo `sha256` do manifesto e extraia cada pacote em uma pasta separada.

Os [registros numéricos do teste](acervo/resultados_teste/) estão no próprio repositório, com [SHA-256 próprios](acervo/resultados_teste/MANIFESTO.json). São cópias dos dois `resultado_modelo.json` originais, sem imagens ou máscaras, e permitem recalcular as métricas com o [conferidor](../scripts/conferir_resultados_publicados.py). Os antigos manifestos anexados às releases foram retirados porque descreviam a composição anterior.

## Onde encontrar cada evidência

- **Treinamento inicial:** em cada pasta de execução do pacote 01, `invocation.json` registra a configuração; `history.json` registra as 100 épocas; `best_*_rgi.pt` contém os pesos selecionados pela validação; `last.pt` guarda o estado de retomada da época 100. As pastas identificam U-Net e U-Mamba.
- **Continuação:** no pacote 02, as pastas `unet/` e `umamba/` contêm históricos até 300 épocas e os respectivos pesos. `extensao.json` descreve a extensão. O registro inicial de configuração conserva o orçamento original de 100 épocas; a conclusão até 300 é conferida nos históricos e nos registros de progresso. Essa etapa foi avaliada na validação.
- **Teste com máscaras:** o antigo pacote 03 foi retirado por incluir máscaras de referência. Seus resultados são apresentados na monografia e nos [JSONs numéricos](acervo/resultados_teste/), sem as imagens e máscaras. O teste utilizou U-Net da época 79 e U-Mamba da época 87.
- **Aplicações em 2024:** nos pacotes 04 e 05, `relatorio.json` documenta cada aplicação; os GeoTIFFs distinguem probabilidades, classificações e concordância. `cenas_stac.json` identifica as cenas do mosaico no pacote 04. O recorte de Monte Belo é uma execução separada e não deve ser somado ao mosaico regional.
- **Divisão e valores:** o pacote 06 contém `divisao_balanceada_v1.json`, `verificacao_numerica.json` e `MATRIZ_DE_EVIDENCIAS.csv`. Esses registros permitem conferir a atribuição dos recortes e a correspondência dos números da monografia com os artefatos.

## Código e alcance da reprodução

O [teste espacial executado](https://github.com/oguel/tcc-umamba/tree/afd587d856835aea0f7c0eafb5d065a9fd598969), a [revisão da continuação do treinamento](https://github.com/oguel/tcc-umamba/tree/19d42d664ddf95114cff1115b8cf2ed71d4e4274) e a [aplicação regional de 2024](https://github.com/oguel/tcc-umamba/tree/fce8437a03bacf9ee5f1712d8812951b0a53ff81) permanecem identificados separadamente. Os hashes da base e da divisão devem ser comparados aos registros da execução antes de reprocessar. Não se deve usar o teste já exposto para escolher hiperparâmetros.

A consulta aos históricos e registros disponíveis não exige treinar novamente. A repetição integral do treinamento exige acesso aos GeoTIFFs e às máscaras da base de entrada, além do ambiente compatível indicado no projeto. A U-Mamba utilizou Linux, CUDA e GPU Tesla T4 no experimento. As imagens e máscaras fornecidas pela Emater-MG não são redistribuídas no repositório. Os antigos pacotes 03 e 07 foram retirados. Os materiais públicos não bastam para repetir integralmente o treinamento e o teste.

As imagens são Sentinel-2 e as máscaras de referência foram fornecidas pela Emater-MG. A disponibilização dos artefatos não caracteriza nova validação da referência. As aplicações exploratórias de 2024 não têm máscaras contemporâneas e não fornecem estimativas de acurácia nessas datas. Os melhores pesos encontrados até 300 épocas não foram submetidos a novo teste espacial nem usados para refazer esses mapas.

## Documentação complementar

A [release de documentação](https://github.com/oguel/tcc-umamba/releases/tag/reproducao-tcc-2026-v2) registra a retirada dos pacotes 07, 08 e 09. Não há download público da base principal nem dos 125 pares históricos nessa release.

O [índice de evidências](acervo/INDICE_EVIDENCIAS_MONOGRAFIA.csv) descreve a localização e a disponibilidade atual de cada evidência, sem apontar arquivos retirados como downloads. O pacote 06 permanece como registro histórico. As figuras e os resultados relevantes continuam apresentados na monografia.

### Correção descritiva da Figura 4

A Figura 4 da monografia revisada em 09/12/2026 está disponível como [SVG corrigido](figuras/figura_04_umamba_corrigida.svg), com [código de geração](../scripts/gerar_figura_umamba.py) e [instruções](REPRODUCAO.md#7-diagrama-da-u-mamba-corrigido-em-dezembro-de-2026). A imagem antiga do pacote 08, retirado da release, foi substituída na monografia: ela mostrava uma conexão de atalho que não existe na implementação executada. Essa correção não corresponde a novo treinamento ou inferência.
