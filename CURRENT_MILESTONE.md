# Estado documentado — 10/12/2026

O planejamento de novembro permanece em [PLAN.md](PLAN.md), identificado como registro histórico. O roteiro de consulta e reprodução é [docs/REPRODUCAO.md](docs/REPRODUCAO.md).

## Experimento registrado

- U-Mamba é a arquitetura principal; U-Net é a referência comparativa.
- Base principal: 206 pares, com 89 para treinamento, 20 para validação, 20 para teste e 77 excluídos na divisão espacial.
- Treinamento inicial até 100 épocas; seleção das épocas 79 (U-Net) e 87 (U-Mamba).
- Teste espacial com esses pesos: IoU de café de 74,89% e 71,11%, respectivamente.
- Continuação até 300 épocas: melhores épocas de validação 103 e 275; sem novo teste espacial desses pesos.
- Aplicações de 2024 são exploratórias, sem máscaras contemporâneas de referência.
- O ensaio histórico com base ampliada mudou os dados e a divisão; não isola o efeito das imagens adicionais.

## Disponibilidade atual

As imagens e máscaras fornecidas pela Emater-MG não são redistribuídas no repositório. Os pacotes 03, 07, 08 e 09 foram retirados das releases. Permanecem os pacotes 01, 02, 04, 05 e 06, os códigos, a documentação e os [registros numéricos do teste](docs/acervo/resultados_teste/).

O conferidor usa os três pacotes públicos 01, 02 e 06 e os JSONs numéricos presentes no código. Essa conferência não executa treinamento ou inferência, nem valida independentemente as máscaras. A repetição integral dos experimentos depende dos dados originais.
