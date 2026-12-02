# Sentiment Validation Note (Phase 3)

- **Model:** `nlptown/bert-base-multilingual-uncased-sentiment`
- **Scored non-empty reviews (selected products):** 4,808
- **Pearson correlation (BERT score vs. star rating):** `0.7499`
- **Spearman correlation (BERT score vs. star rating):** `0.6955`

## Mean BERT Sentiment by Star Rating

| Star Rating | Review Count | Mean BERT Score [-1, 1] | Predicted Negative Share |
|---:|---:|---:|---:|
| 1 | 848 | -0.670 | 92.3% |
| 2 | 238 | -0.524 | 79.4% |
| 3 | 424 | -0.202 | 54.5% |
| 4 | 746 | 0.316 | 19.0% |
| 5 | 2552 | 0.538 | 11.3% |

## Random Sanity-Check Sample (50 Reviews)

| Stars | BERT Score | Neg? | Cleaned Review Text (truncated) |
|---:|---:|:---:|---|
| 5 | 0.76 | No | eficiência responsabilidade cem por cento. |
| 5 | 0.81 | No | entrega rápida adoro stark entrega sempre bem antes do prazo. produtos ótimos |
| 1 | -0.84 | Yes | quero meum dinheiro de volta. ainda não recebi o produto. |
| 2 | -0.76 | Yes | falta entregar falta entregar um dos produtos |
| 5 | 0.16 | No | entrega antes do previsto |
| 5 | 0.20 | No | produto bom, nao tenho nda a reclamar, a entrega foi antes do prazo. |
| 4 | 0.65 | No | bom |
| 4 | 0.64 | No | comprei pela primeira vez e fiquei satisfeito |
| 3 | -0.67 | Yes | tem alguma coisa errada. porque pedi apenas um deste produto e vieram dois (2). |
| 5 | 0.85 | No | muito bom. super indico e com cereteza vou fazer outros pedidos |
| 5 | 0.73 | No | adorei |
| 5 | -0.35 | Yes | o produto é de ótima qualidade e chegou antes do prazo. |
| 4 | 0.58 | No | bem embalado |
| 5 | 0.66 | No | sempre compro na amercanas.com e gisto muito |
| 3 | -0.68 | Yes | entrega favor procurar utra transportadora...correios sem qualidade. |
| 1 | -0.60 | Yes | realizei a compra e no site tinha uma data para entrega só que essa data não foi cumprida |
| 5 | 0.09 | No | recomendo otimo produto otimo vendedor enttrega no prazo |
| 5 | 0.91 | No | eu e minha noiva adoramos!! grande e lindo! |
| 5 | 0.69 | No | produto conforme anunciado. recomendo. |
| 3 | -0.65 | Yes | o kit veio incompleto. está faltando o lençol de baixo e o lençol de cima. gostaria que enviassem. |
| 4 | 0.69 | No | recomendo |
| 5 | 0.85 | No | o produto é de ótima qualidade, foi entregue dentro do prazo, super recomendo. |
| 1 | -0.75 | Yes | produto muito inferior ao que é apresentado na foto e descrição,não gostei e fiz a troca. |
| 3 | -0.34 | Yes | otimo |
| 1 | -0.85 | Yes | meu produto não foi entregue e tive que retirar no correio,quero o ressarcimento do frete por favor. |
| 5 | -0.42 | Yes | gostei da atenção, entrega no prazo não gostei do produto. |
| 5 | 0.28 | No | nota 10 tudo dentro do combinado |
| 1 | -0.89 | Yes | produto não entregue e nenhuma explicação do que ocorreu. |
| 1 | -0.86 | Yes | a entrega deste produto só foi possível após reclamação e mediação pelo reclameaqui. lannister tento |
| 4 | 0.25 | No | satisfação da compra só não gostei do acabamento do produto, no mais tudo certo... obrigado. |
| 5 | 0.57 | No | positiva |
| 5 | 0.69 | No | loja recomendada |
| 4 | 0.87 | No | excelente |
| 4 | -0.33 | Yes | comprem, mas o frete e muito caro, poderia ser mais em conta, ou entregue na loja de sua cidade para |
| 3 | 0.50 | No | bom achei diferente do anunciado,mas tá valendo pelo custo benefício! |
| 5 | 0.65 | No | bom |
| 3 | -0.46 | Yes | so recebemos um relogio pelo correio att |
| 4 | 0.58 | No | tudo certo. |
| 1 | -0.97 | Yes | o produto é replica de material frágil, paguei 125 fora quase 30 de frete por uma réplica, enquato n |
| 4 | 0.66 | No | o produto está dentro que eu esperava, a loja continua tendo a minha confiança |
| 1 | -0.71 | Yes | comprei rosa com braços brancos e entregam toda preta ? |
| 5 | 0.29 | No | entrega rápida ...são lindas amei . |
| 5 | 0.72 | No | produto mto bonito! recomendo. |
| 3 | 0.82 | No | eu adorei muito. |
| 5 | 0.85 | No | ótima carteira muito bom . recomendo a todos comprar ! |
| 5 | 0.62 | No | são um pouco pequenas, 5,5 pol, mas o desconhecimento foi meu. os produtos mostram a que vem e tem u |
| 5 | 0.77 | No | recomendo foi muito fácil e rápida a compra e entrega. |
| 5 | 0.92 | No | ótimo produto!! linda cortina, delicada em perfeito estado!! |
| 5 | 0.53 | No | produto bom, chego rapido |
| 3 | 0.02 | No | ótimo produto em todos os aspectos, porém comprei 02 e só recebi 01, estou esperando uma resposta pa |