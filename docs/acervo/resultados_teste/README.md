# Registros numéricos do teste espacial

`unet.json` e `umamba.json` são cópias dos arquivos `resultado_modelo.json` do teste espacial original. Os bytes foram preservados e seus hashes estão em [MANIFESTO.json](MANIFESTO.json).

Esses registros contêm as matrizes de confusão, métricas agregadas e por recorte, épocas dos pesos, contagem de parâmetros, medições de inferência e ambiente. Não contêm imagens, máscaras, probabilidades por pixel nem pesos. Não correspondem a novo treinamento ou nova inferência.

- Pesos avaliados: época 79 da U-Net e época 87 da U-Mamba.
- Mesmos 20 recortes de teste para as duas redes.
- IoU por ocorrências de pixels: 74,89% e 71,11%, respectivamente.
- Os pesos selecionados na extensão até 300 épocas não foram submetidos a novo teste espacial.

O [conferidor](../../../scripts/conferir_resultados_publicados.py) recalcula as métricas a partir das contagens. Consulte o [roteiro](../../REPRODUCAO.md#2-conferir-os-números-sem-gpu) para verificar também os históricos e a divisão.

A consistência desses números não valida independentemente as máscaras nem permite repetir o treinamento sem os dados de entrada. As imagens e máscaras fornecidas pela Emater-MG não são redistribuídas no repositório.
