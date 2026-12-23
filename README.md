# Protocolo de evaluación comparativa con diagrama de diferencia crítica para decodificar la intención de movimiento de mano desde EEG orientado a órtesis en lesión medular

[![Licencia: MIT](https://img.shields.io/badge/licencia-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25550181.svg)](https://doi.org/10.5281/zenodo.25550181)

**Este repositorio contiene el código y los resultados del artículo.** El código de la evaluación está en [`v5/code`](v5/code), el de la ablación exploratoria de banda en [`v5/ablacion_banda/code`](v5/ablacion_banda/code), las tablas de resultados en [`v5/tablas`](v5/tablas) y el registro de procedencia (SHA-256 de los archivos ejecutados) en [`v5/PROCEDENCIA.md`](v5/PROCEDENCIA.md). **No contiene datos EEG:** se descargan de sus fuentes oficiales.

**Autores:** David Aogusto Rodriguez Chamorro (estudiante) y Carlos Diego Ferrin Bolaños (director). Universidad Santiago de Cali, Facultad de Ingeniería, Maestría en Informática.

## Resumen
La electroencefalografía (EEG) permite detectar la intención de mover la mano para controlar órtesis en lesión medular (LM), pero suele evaluarse de formas que inflan el desempeño: datos de una misma persona en entrenamiento y prueba, un solo conjunto y solo la exactitud. Para determinar qué modelos difieren significativamente, el artículo propone un protocolo con diez particiones repetidas disjuntas por participante, configuración fijada de antemano, permutación de etiquetas como control de la fuga que depende de ellas y comparación con la prueba de Friedman, la prueba post hoc de Nemenyi y un diagrama de diferencia crítica (DC).

El protocolo se aplicó a seis modelos (**CSP+LDA, FBCSP+SVM, MDM, EEGNet, ShallowConvNet y DeepConvNet**) en seis conjuntos de evaluación de tres bases de BNCI Horizon 2020 (001-2017 ejecución e imaginación, 001-2019 con lesión medular, y 001-2020 con electrodos de gel, agua y secos).

Resultados principales:
- En 001-2017 y 001-2019, solo las redes convolucionales superaron el azar de forma robusta. La mejor exactitud balanceada fue la de EEGNet: 0.263 frente a 0.143 en 001-2017 ejecución y 0.258 frente a 0.200 en el conjunto con lesión medular (*p* de Holm = 0.036).
- **14 de las 36 combinaciones** de modelo y conjunto fueron robustas (*p* de Holm < 0.05 e IC 95 % por encima del azar).
- Friedman mostró diferencias entre los rangos de los seis modelos (χ²(5) = 22.48; *p* < 0.001; Iman-Davenport F(5, 25) = 14.94). Rangos promedio: EEGNet 1.67, ShallowConvNet 2.17, DeepConvNet 2.33, MDM 4.50, CSP+LDA 5.00 y FBCSP+SVM 5.33.
- Con DC = 3.08, Nemenyi separó a EEGNet de CSP+LDA (diferencia de rangos 3.33) y de FBCSP+SVM (3.67), y a ShallowConvNet de FBCSP+SVM (3.17). **Ningún modelo fue superior a todos los demás.**
- Una ablación exploratoria sugirió una posible contribución de la banda de 0.5–3 Hz a esa ventaja: EEGNet restringida a 0.5–3 Hz obtuvo valores próximos a los de banda ancha, mientras que en 8–30 Hz cayó al azar salvo en 001-2017 ejecución.

Los efectos son pequeños; el aporte principal del trabajo es el protocolo.

> **Conjunto de evaluación:** cada combinación de base de datos y condición que se evalúa por separado (001-2017 ejecución, 001-2017 imaginación, 001-2019 lesión medular; 001-2020 gel, agua y seco). En las pruebas estadísticas, cada conjunto de evaluación actúa como un bloque (N = 6).

## Resultados principales (Tabla 4 del artículo)
Exactitud balanceada entre participantes: media de 10 particiones y, entre paréntesis, IC 95 % por bootstrap de participantes; † combinación robusta (*p* de Holm < 0.05 e IC por encima del azar). Fuente: [`v5/tablas/v5_cross_subject_summary_holm.csv`](v5/tablas/v5_cross_subject_summary_holm.csv).

| Conjunto de evaluación | Azar | CSP+LDA | FBCSP+SVM | MDM | EEGNet | ShallowConvNet | DeepConvNet |
|---|---|---|---|---|---|---|---|
| 001-2017 ejecución | 0.143 | 0.138 (0.136–0.149) | 0.140 (0.135–0.146) | 0.149 (0.145–0.152) | **0.263†** (0.236–0.286) | 0.223† (0.209–0.252) | 0.207† (0.193–0.228) |
| 001-2017 imaginación | 0.143 | 0.143 (0.138–0.147) | 0.141 (0.135–0.147) | 0.147 (0.142–0.149) | **0.198†** (0.190–0.211) | 0.193† (0.184–0.204) | 0.164† (0.158–0.174) |
| 001-2019 lesión medular | 0.200 | 0.198 (0.193–0.217) | 0.201 (0.195–0.209) | 0.205 (0.197–0.227) | **0.258†** (0.249–0.293) | 0.231† (0.222–0.245) | 0.244† (0.234–0.256) |
| 001-2020 gel | 0.500 | 0.521† (0.511–0.536) | 0.511 (0.504–0.529) | 0.517 (0.500–0.544) | 0.528 (0.500–0.542) | 0.529 (0.497–0.564) | 0.518 (0.497–0.526) |
| 001-2020 agua | 0.500 | 0.483 (0.464–0.494) | 0.502 (0.491–0.512) | 0.495 (0.483–0.510) | 0.527† (0.506–0.546) | 0.524 (0.497–0.538) | 0.541† (0.522–0.553) |
| 001-2020 seco | 0.500 | 0.512 (0.495–0.524) | 0.498 (0.478–0.509) | 0.502 (0.492–0.515) | 0.517 (0.497–0.530) | 0.535† (0.516–0.557) | 0.557† (0.535–0.582) |

**Comparación global (Friedman, Nemenyi y diagrama de diferencia crítica):**
- Friedman sobre las exactitudes balanceadas medias, con corrección por empates: χ²(5) = 22.48; *p* < 0.001. Iman-Davenport: F(5, 25) = 14.94; *p* < 0.001. Diferencia crítica DC = 3.08 (q_α = 2.850, α = 0.05, k = 6, N = 6).
- Nemenyi: diferencias significativas en EEGNet–CSP+LDA (3.33), EEGNet–FBCSP+SVM (3.67) y ShallowConvNet–FBCSP+SVM (3.17).
- Los seis bloques no son independientes, por lo que Friedman y Nemenyi se leen como una descripción exploratoria; la decisión se basó en la comparación de cada combinación con su propio azar.

**Controles:**
- Dentro de cada participante, la señal de 0.5 a 3 Hz superó el azar en 001-2017 ejecución (0.205), 001-2017 imaginación (0.180), 001-2019 (0.391) y 001-2020 gel (0.550), pero no en 001-2020 agua (0.507) ni seco (0.505).
- Los mejores modelos de cada conjunto superaron los 200 reentrenamientos con etiquetas de entrenamiento permutadas (*p* = 0.005 en los seis conjuntos).

**Ablación exploratoria de banda (Tabla 5 del artículo):** fuente [`v5/tablas/ablation_summary_36.csv`](v5/tablas/ablation_summary_36.csv). EEGNet en 0.5–3 Hz (A1) superó el azar en cinco de seis conjuntos; EEGNet en 8–30 Hz (A2) quedó en el azar salvo en 001-2017 ejecución; A1 superó a A2 en 001-2017 ejecución, 001-2017 imaginación y 001-2019; Tensor-CSPNet en banda baja (C1) superó el azar en 001-2017 y 001-2019, pero no en 001-2020.

## Alcance de la evaluación (Figura 1)

![Flujo de una BCI motora para el control de una órtesis de mano](figures/Figura_pipeline_BCI.png)

**Figura 1.** Flujo de una BCI motora para el control de una órtesis de mano y alcance de la evaluación de este trabajo. El recuadro naranja delimita el alcance de la **evaluación offline**, que cubre los **pasos 3 a 5** (segmentación en épocas, extracción de características o aprendizaje profundo, y decodificación de la intención). El **paso 6** (comando a la órtesis de mano) y la validación en línea en lazo cerrado quedan **fuera del alcance**.

## Correspondencia entre el artículo y el repositorio
| Elemento del artículo | Contenido | Archivo en el repositorio |
|---|---|---|
| Tabla 1 | Correspondencia entre objetivos específicos, etapas y secciones del artículo | — (texto del artículo) |
| Tabla 2 | Conjuntos de evaluación y participantes | [docs/DATOS.md](docs/DATOS.md) |
| Tabla 3 | Requisitos para que un diagrama DC sea admisible | — (texto del artículo) |
| Tabla 4 | Exactitud balanceada entre participantes (6 modelos × 6 conjuntos, IC y robustez con Holm) | [`v5/tablas/v5_cross_subject_summary_holm.csv`](v5/tablas/v5_cross_subject_summary_holm.csv) |
| Tabla 5 | Ablación exploratoria de banda (A0, A1, A2, B1, C1 y contrastes) | [`v5/tablas/ablation_summary_36.csv`](v5/tablas/ablation_summary_36.csv) |
| Tabla 6 | Comparación de los seis modelos: estrategia, razón de inclusión, rango medio y resultados robustos | [`v5/code/models.py`](v5/code/models.py), [`v5/tablas/v5_cross_subject_summary_holm.csv`](v5/tablas/v5_cross_subject_summary_holm.csv) |
| Figura 1 | Flujo de una BCI motora y alcance de la evaluación | [`figures/Figura_pipeline_BCI.png`](figures/Figura_pipeline_BCI.png), [`scripts/make_fig_pipeline_bci.py`](scripts/make_fig_pipeline_bci.py) |
| Figuras 2 y 3 | Etapas del protocolo y flujo PRISMA de la revisión estructurada | — (figuras del artículo) |
| Figuras 4 y 5 | Diagrama de diferencia crítica y exactitud balanceada por modelo | [`v5/tablas/v5_cross_subject_summary_holm.csv`](v5/tablas/v5_cross_subject_summary_holm.csv) (datos de origen) |
| Código de la evaluación | Épocas, seis modelos y evaluación entre participantes | [`v5/code`](v5/code) |
| Código de la ablación exploratoria | Brazos A1, A2, B1 y C1 (Tensor-CSPNet) | [`v5/ablacion_banda/code`](v5/ablacion_banda/code) |
| Tiempos de entrenamiento de las redes | Segundos por partición | [`v5/tablas/v5_timing.csv`](v5/tablas/v5_timing.csv) |
| Registro de procedencia | SHA-256 de los archivos ejecutados y adaptaciones de la versión pública | [`v5/PROCEDENCIA.md`](v5/PROCEDENCIA.md) |
| Licencia | MIT | [`LICENSE`](LICENSE) |

## Mapa del repositorio
```
├── README.md                     # esta portada
├── LICENSE                       # licencia MIT
├── CITATION.cff                  # datos de cita
├── v5/                           # código y resultados del artículo
│   ├── README.md                 #   descripción e instrucciones de reproducción
│   ├── code/                     #   extract_epochs.py, models.py, evaluate.py
│   ├── ablacion_banda/           #   código y configuración de la ablación exploratoria de banda
│   ├── scripts/                  #   descarga, descompresión y control con etiquetas permutadas
│   ├── tablas/                   #   resultados agregados (sin datos por participante)
│   ├── PROCEDENCIA.md            #   SHA-256 de los archivos ejecutados
│   └── requirements_v5_pip_freeze.txt  # entorno exacto de la ejecución
└── (raíz)                        # material heredado de una fase exploratoria preliminar; ver la nota final
```

## Inicio rápido
Las instrucciones completas están en [`v5/README.md`](v5/README.md).
1. **Clonar el repositorio.**
   ```bash
   git clone https://github.com/carlosferrinbolanos-design/Protocolo-Evaluacion-Modelos-Clasificacion-EEG-Intencion-Movimiento.git
   cd Protocolo-Evaluacion-Modelos-Clasificacion-EEG-Intencion-Movimiento
   ```
2. **Consultar los resultados sin ejecutar nada:** abra [`v5/tablas/v5_cross_subject_summary_holm.csv`](v5/tablas/v5_cross_subject_summary_holm.csv) y [`v5/tablas/ablation_summary_36.csv`](v5/tablas/ablation_summary_36.csv).
3. **Datos públicos.** Descargue de BNCI Horizon 2020 (<https://bnci-horizon-2020.eu/database/data-sets>) los conjuntos 001-2017, 001-2019 (el participante P01 desde Zenodo, <https://zenodo.org/records/2222268>) y 001-2020. Los datos no se redistribuyen aquí.
4. **Entorno.** Python 3.12 y `pip install -r v5/requirements_v5_pip_freeze.txt`. Para el brazo C1, además, `pip install spd_learn==0.2.1`. Las redes se entrenaron con CUDA.
5. **Épocas.** `python v5/code/extract_epochs.py 001-2017 <raíz_extraída_001-2017> v5/epochs` (y lo mismo con 001-2019 y 001-2020).
6. **Evaluación.** Desde `v5/code`, ejecute `python evaluate.py cross ../epochs ../results CSP_LDA,FBCSP_SVM,MDM,EEGNet,ShallowConvNet,DeepConvNet`, luego `python evaluate.py score ../results` y después `bash ../scripts/run_permtrain.sh`.
7. **Ablación.** Desde `v5/ablacion_banda/code`, ejecute `python ablation_v1_en_ejecucion.py all`; para C1, `python c1/c1_runner_v2.py` y después `python c1/score_c1.py`.
8. Compare con `v5/tablas/`. El entrenamiento en GPU no es reproducible bit a bit, así que se esperan diferencias pequeñas en las redes.

## Datos
Los registros de BNCI 001-2017 ([10.5281/zenodo.834976](https://doi.org/10.5281/zenodo.834976)), 001-2019 ([10.5281/zenodo.2222268](https://doi.org/10.5281/zenodo.2222268)) y 001-2020 (BNCI Horizon 2020) tienen licencia CC BY 4.0 y **no se redistribuyen**.

## Limitaciones
Las principales, según el artículo, son:
- Los seis bloques provienen de tres estudios y no son independientes (N = 6), por lo que Friedman y Nemenyi son exploratorios.
- Las bandas de entrada se fijaron de manera distinta para cada familia (8–30 Hz en los métodos clásicos, desde 0.5 Hz en las redes), así que la comparación entre familias está confundida con la banda; la ablación examina esa diferencia de forma exploratoria.
- En 001-2017 ejecución y en 001-2020, la ventana incluye la ejecución del movimiento, y no se eliminó el EOG; parte de lo decodificado podría provenir de artefactos.
- La corrida principal reporta solo exactitud balanceada; el MCC no se calculó en la evaluación principal.
- La evaluación fue solo offline: no se midió el desempeño en línea ni el tiempo de inferencia.

## Cita
> Rodriguez Chamorro, D. A., y Ferrin Bolaños, C. D. (2026). *Protocolo de evaluación comparativa con diagrama de diferencia crítica para decodificar la intención de movimiento de mano desde EEG orientado a órtesis en lesión medular.* [Revista, volumen, páginas y DOI por completar cuando se publique.]

Para citar el código y los resultados archivados en Zenodo: Rodriguez Chamorro, D. A., y Ferrin Bolaños, C. D. (2026). *Comparación de técnicas de aprendizaje de máquina para la decodificación de intención de movimiento de la mano a partir de señales superficiales de EEG orientado al comando de una órtesis robótica: código y resultados* [Software]. Zenodo. [https://doi.org/10.5281/zenodo.25550181](https://doi.org/10.5281/zenodo.25550181)

Ver también [`CITATION.cff`](CITATION.cff). Si usa los datos, cite además a Ofner et al. (2017, 2019) y Schwarz et al. (2020).

## Licencia
El código tiene licencia [MIT](LICENSE). Los datos pertenecen a sus autores (CC BY 4.0).

## Otros contenidos del repositorio
Los scripts, el cuaderno y las salidas heredados que se encuentran en la raíz del repositorio (`TESIS_pipeline_reproducible.ipynb`, `RESULTS.md`, `scripts/`, `configs/`, `manifests/`, `preds/`, `tables/`, `figures/` y `docs/`) corresponden a una fase exploratoria preliminar anterior del estudio y se conservan como registro. Los resultados publicados del artículo corresponden a la evaluación definitiva enlazada al inicio de esta página (carpeta [`v5/`](v5/README.md)).
