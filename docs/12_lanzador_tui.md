# 12. Lanzador en la terminal: `hydra_tui.py`

```bash
./hydra_tui.py                # parte de los cuatro JSON de la raíz
./hydra_tui.py <carpeta>      # parte de otra simulación: una preparada aquí, la carpeta
                              # UUID_… de un run o pile/<JobId>
```

`uv` le da Textual en un entorno propio (la primera vez lo descarga): el `.venv` de las
simulaciones no cambia. Los JSON de los que se parte nunca se modifican.

Todo se puede hacer sólo con el teclado o sólo con el ratón (salvo escribir en las casillas).
Las ventanas son niveles: barra de ventanas > pestañas > campos > opciones de un módulo o lista
abierta. **Enter** baja un nivel y **Esc** sube uno.

| Tecla | Acción |
|---|---|
| Enter | Entrar en la ventana o pestaña; abrir una lista; pulsar un botón; en una casilla, pasar a la siguiente |
| Esc | Volver al nivel superior; cerrar una lista o un diálogo sin cambiar nada |
| Flechas | Cambiar de ventana o pestaña (← →) y moverse entre los campos (en una casilla, ← → salen de ella al llegar al extremo del texto) |
| Tab, Mayús+Tab | Control siguiente y anterior; Av Pág y Re Pág desplazan la pestaña |
| F1, F2, F3 | Ventanas Simulación, Postprocesado y Run |
| Ctrl+O, Ctrl+S | Abrir una simulación, guardar |
| F4, o doble clic | Explicar qué es lo que tiene el foco, para qué sirve y qué valores toma |
| F5 | Validar (montaje en seco) |
| F9 | Run: validar, confirmar y lanzar |
| Ctrl+Q | Salir |

En el árbol de la arquitectura, además: Enter va a las opciones del módulo, `a` añade, `s`
sustituye, Supr borra y Mayús+↑/↓ mueve el módulo. En la confirmación del lanzamiento el foco
empieza en **Cancelar**: hay que ir a **Lanzar** para enviarlo.

**Explicaciones.** Un doble clic sobre cualquier cosa (una opción, un botón, una pestaña, un módulo
del árbol) abre un cuadro con qué es, para qué se utiliza y un ejemplo de valores, y no cambia
nada más: por eso los botones y los interruptores esperan 0,3 s antes de actuar. Los textos están
en `launcher/help.toml`; un módulo u opción nuevos se explican añadiendo ahí una línea, y un test
avisa de los que faltan.

En las casillas se escribe JSON (`[2, 2]`, `null`) o texto sin comillas
(`exp(0.007,0.0005)`). Un valor mal escrito se pone en rojo, no se guarda e impide lanzar.
Una casilla «por defecto: …» vacía no escribe la clave.

## 12.1 Simulación

| Pestaña | Contenido |
|---|---|
| Hamiltoniano | Modelo, parámetros, red, `sz_total` y unidades. **Barrer** convierte una constante en una lista (`J2` → `J2_list`) y **Fijar** hace lo contrario |
| Arquitectura | La plantilla de cada etapa como árbol, las opciones del módulo elegido, las simetrías y las opciones de la etapa |
| Muestreo | Sampler, semilla y precisión |
| Entrenamiento | Periodos de cada etapa (épocas, módulos, lr), `diag_shift`, driver y optimizador. **+ opción** añade claves que no están en el JSON (`on_the_fly = false`) |
| Callbacks | Keeper, checkpoints y diagnósticos |
| Arranque | `load_model`: arranque en caliente desde otro run |

**Montar una red.** **Añadir** abre la lista de módulos, que se filtra al escribir y explica el
módulo marcado. **Enter** o **Elegir** lo pone dentro del módulo de flujo elegido en el árbol, o
junto al módulo simple elegido. Las opciones
de un módulo de flujo son de ese nodo; las de un módulo simple son las de `storage` y valen
para todas sus apariciones. **+ etapa** copia la última etapa y añade su eon al schedule.
**Nombre según el sector** pone el nombre de la convención (`CvT3OH000`).

Los módulos, modelos, reglas y drivers se leen de los registros del código al arrancar
(`launcher/catalog.py`): un módulo nuevo registrado en `Hydra/NN/__init__.py` aparece solo.

## 12.2 Postprocesado

Lista de scripts de Python del repositorio que se ejecutan en orden cuando termina la
simulación: los de §8.5 y §8.8 o uno propio. Argumentos especiales: `{run}` (carpeta del run),
`{results}` (su JSON de resultados) y `{write_folder}` (`write_folder_sim`). Un paso se ejecuta
una vez por run terminado o una sola vez al final.

Con algún paso, el trabajo no ejecuta `VMC_simulation.py` sino `run_pipeline.py`, que lanza la
simulación y después los pasos **en el mismo trabajo**: sin dependencias entre trabajos y con la
GPU ya asignada. Un paso que falla no detiene los siguientes. El tiempo pedido debe incluirlos.

## 12.3 Run

Máquina, GPU, partición, nodo, tiempo, dependencia, nombre y carpeta de resultados, con el
comando exacto a la vista. Sólo aparecen las opciones que tiene el `pile` de cada máquina
(`launcher/hosts.py`).

* **Dependencia**: `pile -d` es `afterany`, arranca aunque el otro trabajo falle (§9.2).
* **Nodo**: `pile` no permite elegirlo; tras enviar el trabajo se fija con
  `scontrol update … ReqNodeList`. Si el trabajo ya ha arrancado, avisa y sigue donde esté.

**RUN** hace, en este orden, y se detiene en el primer fallo:

1. Comprueba lo que se ve sin construir la red: módulos incompletos, pasos, recursos.
2. Guarda la simulación en `Simulation_configurations/<ronda>/<nombre>/`: `config_files/` (los
   JSON que lee el trabajo, sólo con la evolución elegida) y `run.json` (esta ventana).
3. En un clúster, comprueba que su repositorio está en el mismo commit y sin cambios.
4. Monta la simulación en seco en CPU con `validate_configs.py` (§9.2) sobre los ficheros
   guardados, con 12 GB de memoria virtual como mucho.
5. Pide confirmación con el resumen, los avisos y el comando.
6. En un clúster, copia la carpeta con `rsync` (lo que sustituye queda en `previous/<fecha>/`).
   Ejecuta `pile` y apunta el JobId en `Simulation_configurations/launches.tsv`.

Los clústeres se usan con `ssh garmonegro`, `ssh cesga` y `ssh agustina`, sin contraseña ni
preguntas: la clave tiene que estar en el agente SSH. En un worktree sólo se puede validar o
lanzar a un clúster; las simulaciones locales salen del repositorio original.

## 12.4 Código y tests

| Fichero | Contenido |
|---|---|
| `launcher/experiment.py` | La simulación que se prepara y sus ficheros |
| `launcher/architecture.py`, `schedule.py`, `sweeps.py` | Edición de la plantilla, del schedule y de los barridos |
| `launcher/hosts.py` | Máquinas y comando de `pile` |
| `launcher/launch.py` | Comprobaciones, montaje en seco y envío |
| `launcher/help.toml`, `help.py`, `help_screen.py` | Explicaciones: textos, a qué control va cada uno y el cuadro |
| `launcher/navigation.py` | Teclado: niveles, flechas y foco |
| `launcher/app.py`, `*_pane*.py`, `fields.py` | Ventanas (Textual) |

El `.venv` no tiene Textual y se salta los tests de las ventanas. Con ellos:

```bash
uv run --no-project --with "textual>=8,<9" --with pytest pytest pytests/test_launcher
```
