# Detecção de Intrusões baseada em Perfil Comportamental de DNS utilizando Redes Neurais

A crescente sofisticação dos ataques cibernéticos direcionados ao Domain Name System (DNS) exige soluções eficazes para monitoramento e detecção de comportamentos maliciosos. Assim, este repositório reúne o trabalho de desenvolvimento de um Sistema de Detecção de Intrusões (IDS) baseado em redes neurais e análise comportamental do tráfego DNS. Os modelos são treinados com o dataset `BCCC-CIC-Bell-DNS-2024`, utilizando técnicas de tratamento de dados, seleção de *features*, explicabilidade (SHAP) e criação de perfis comportamentais para melhor precisão da detecção.

Com os dados providos de um analisador de tráfego na camada de aplicação (`ALFlowLyzer`), o sistema visa processar, extrair padrões e atributos relevantes do tráfego DNS, bem como classificá-lo entre legítimo ou maligno, categorizando-o em *malware*, *phishing* ou *spam*. O desempenho é avaliado por meio de experimentos, considerando métricas de acurácia, precisão, *recall* e *F1-score* para examinar a eficácia do modelo.

Com isso, o projeto objetiva o desenvolvimento de um IDS eficiente capaz de detectar comportamentos maliciosos em tráfego DNS, utilizando recursos e técnicas de aprendizado de máquina para o treinamento do sistema.

## Documentação e Publicação

- **Site do TCC (MAC0500 — IME/USP):** [Um Sistema Baseado em Redes Neurais para Detecção de Intrusão em Tráfego DNS](https://www.linux.ime.usp.br/~gihirata/mac0500/) — contém a monografia, o pôster e os slides da apresentação.
- **Artigo publicado:** [Detecção de Intrusões em Tráfego DNS utilizando Redes Neurais e Explicabilidade (XLIV SBRC 2026)](https://sol.sbc.org.br/index.php/sbrc_estendido/article/view/42613) — premiado como melhor artigo do Workshop de Trabalhos de Iniciação Científica e de Graduação.

## Apoio

Esta pesquisa é parte do CPE SMARTNESS (FAPESP 21/00199-8). Também é suportada pelo projeto FAPESP 25/22251-2.
