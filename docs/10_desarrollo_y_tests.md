# 10. Entorno, desarrollo y tests

## 10.1 Entorno

* Python 3.12 en `.venv`, gestionado con `uv`. `uv.lock` está versionado y fija todas las
  versiones: se instala con `uv sync --locked`, igual en local y en los clusters (entre
  rondas: un cambio de versiones puede mover los números). Tras cambiar `pyproject.toml`,
  `uv lock` y el lock va en el mismo commit. El grupo `dev` añade ruff y pre-commit.
  `requirements.txt` está desactualizado.
* Versiones: jax/jaxlib 0.11.0 (CUDA 13), netket 3.22.3, flax 0.12.8, optax 0.2.8,
  orbax-checkpoint 0.11.39, numpy 2.3.5, scipy 1.17.0.
* `Hydra` y `CouplingModel` no se instalan: se importan desde la raíz del repositorio (los
  scripts de la raíz llevan el shebang `.venv/bin/python`).
* `VMC_simulation.py` fuerza la GPU, desactiva la preasignación de memoria de XLA y activa
  float64 (`jax_enable_x64`).
* Si la compilación en GPU falla con `ptxas … could not be opened`, defina `TMPDIR` a una
  carpeta escribible.
* En clusters, `sbatch_runner` activa `.venv` (o el entorno conda `conda_env`).

## 10.2 Estructura del código

```
VMC_simulation.py        punto de entrada
irrep_catalog.py         catálogo de grupos pequeños e irreps (§7.2)
CouplingModel/           redes (lattice/) y Hamiltonianos (model/), ModelFactory
Hydra/
  NN/                    constructor de redes: Hydra.py, NeuralNetwork.py, utils.py,
                         toolbox.py, precision.py, arch_diagram.py
    NN/FluxModules/      Sequential, Sequivariant, SingleModule, SplitTraining, Transversal
    NN/SingleModules/    ViT2D, CvT3, CvT…, CNN…, MLP, cabezas (FluxFunc.py), fases
    NN/Symm/             Z2, Traslation, C4v, Real
    ARNN/                redes autorregresivas (ARViT)
  schedule/              Schedule, funciones lin/exp/sig, máscaras, optimizador
  sampler/               SamplerFactory, reglas, estados iniciales
  VMC/                   VMCBuilder y drivers
  callback/              BestIterKeeper, Checkpoint, plotters, SanityMonitor, LeavesGradient
  exact_diagonalization.py, observables.py, correlations.py
  little_groups.py       grupos pequeños del envoltorio C4v, irreps y proyectores (§4.4)
  sector_compatibility.py  compatibilidad de sectores antes de lanzar (§4.5)
  label_utils.py         nombres de carpetas y ficheros
  saveNload.py           escritura del JSON y recarga de estados
  run_manifest.py        manifiesto de cada punto (procedencia, §8.3.1)
  display.py, dynamic_plots.py, utils.py
pytests/                 tests
Simulations_claude/      generadores y documentación de campañas (no versionado)
docs/                    este manual
```

Principio de diseño: **todo nuevo elemento debe poder controlarse desde los cuatro JSON**
(registros de clases y claves de configuración, no constantes en el código).

## 10.3 Tests

```bash
JAX_PLATFORMS=cpu TMPDIR=<carpeta> .venv/bin/python -m pytest pytests -q        # suite por defecto
JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_<área> -q              # un área
```

Ejecute siempre `python -m pytest` desde la raíz (algunos tests importan desde el directorio
actual).

Los tests lentos o de GPU llevan las marcas `slow` o `gpu` y quedan fuera de la suite por
defecto (`pyproject.toml`); se ejecutan con `-m slow` o `-m gpu`.

### Formato, pre-commit y comprobación antes de un push

* `ruff` (línea de 88) da formato a todo el código y comprueba los errores (sintaxis y nombres
  no definidos); el formato no se discute en las revisiones.
* Hooks de pre-commit, una vez por máquina y clon: `uv tool install pre-commit==4.6.2 &&
  pre-commit install` (pre-commit lleva su propio entorno y no toca `.venv`).
  Antes de cada commit pasan ruff check, ruff format, YAML/TOML, marcas de conflicto,
  ficheros grandes y nada de commits en `main`.
* No hay CI en GitHub: la comprobación es local. Antes de cada push, los hooks sobre todos
  los ficheros y la suite por defecto en CPU, con la memoria limitada (un test sin tope
  puede tumbar la sesión):

  ```bash
  pre-commit run --all-files
  (ulimit -v 20971520; JAX_PLATFORMS=cpu TMPDIR=<carpeta> nice -n 10 \
      .venv/bin/python -m pytest pytests -q)
  ```

| Módulo | Qué verifica |
|---|---|
| `test_arnn` | ARViT y ARNNWrapper: autorregresividad, normalización, muestreo directo |
| `test_callbacks/test_energy_from_log` | Los callbacks usan la energía del log (igual a ⟨H⟩) |
| `test_callbacks/test_keeper_orbax` | Modos del keeper en disco, restauración, stages, `start_fraction`, carga desde `_best.orbax`, puntuación conjunta, traza |
| `test_callbacks/test_keeper_pareto` | Modo `pareto`: dominancia, frontera acotada con los extremos, disco e índice, un frente por stage, los demás modos sin cambios |
| `test_coupling_model` | J1-J2 frente a Heisenberg de NetKet, unidades, barridos; simetrías declaradas de cada modelo frente a la comprobación exacta en 4x4 |
| `test_depthwise` | Convolución depthwise circular, `jacrev` bajo la malla de NetKet |
| `test_diagram` | Diagrama de arquitectura |
| `test_equivariance` | Equivariancia de CNNLiang, CvT, CvT3 (todas las opciones) y ViT2D; C4v (también en M y X); CTWF: parámetros del artículo, evaluación independiente en NumPy, momentos con `"site"`, las 16 operaciones y float32; BackflowPairingHead: determinante frente al pfaffiano fermiónico, fórmula en NumPy, momento (0, 0) con Sequential y cualquier k con Sequivariant, float32, sesgo DSL; funciones de emparejamiento BCS frente al estado exacto en el espacio de Fock |
| `test_hydra/test_multistage` | Stages, trasplante, `change_attr`, envoltorios activados en stages posteriores; arranque en caliente de un checkpoint de CvT3 `attn_bias: "none"` en una `"relative"` (misma ψ) |
| `test_irreps` | ED por sectores frente al proyector denso; modos de Sequivariant y coset; grupos pequeños y catálogos 4x4, 6x6 y 8x8; sectores (q, z2, ρ) de J1-J2 4x4 por ED; compatibilidad de sectores (también `sz_total: 0` con BackflowPairingHead) y rechazo antes de lanzar |
| `test_labels` | Etiquetas estables, `arch_label`, `experiment_name` |
| `test_run_manifest` | Manifiesto del punto y registro de runs (`query_runs.py`) |
| `test_trace_lineage` | Linaje de arranques en caliente (`trace_lineage.py`, `Hydra/lineage.py`), gráfica de linaje y correos de `mail_finished_runs.py`, sobre un árbol de runs falso |
| `test_sampler` | Resolución del bloque del sampler, reglas, estados iniciales |
| `test_statistics` | Calibración de las barras de error de NetKet con réplicas frente a ⟨H⟩ exacto (4x4): ~68 % dentro de 1σ y ~95 % dentro de 2σ con muestras autocorrelacionadas |
| `test_validate_configs` | `validate_configs.py`: todos los errores a la vez, sólo las entradas seleccionadas, montaje en seco con dos stages, claves conocidas al día con la fábrica de callbacks, sectores de simetría |
| `test_launcher` | Lanzador (capítulo 12): plantilla, schedule, barridos, ficheros, comando de `pile` de cada máquina, montaje en seco y envío con un `pile` simulado; las ventanas, sólo con Textual |
| `test_run_pipeline.py` | `run_pipeline.py`: runs del trabajo, comandos de cada paso, pasos mal escritos y códigos de salida |
| `test_schedule` | Códigos de submódulo, modos, diag_shift por eon |

## 10.4 Convenciones

* Nombres de selección: `<Módulo><Cabeza><n_y n_x z2>` + sufijo (`CvT3OH221`).
* Unidades de energía por defecto: Pauli.
* Ejes de la red: `(L0, L1)` = (y, x); irreps `(n_y, n_x)`.
* Las claves de configuración que no son `selection` son de uso personal: guardar
  variantes en los JSON no afecta a la simulación.
