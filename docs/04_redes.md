# 4. Redes neuronales: el constructor Hydra

El paquete `Hydra/NN/` convierte una descripción en JSON (config2 + config3) en un modelo
flax listo para NetKet, y permite que la arquitectura **evolucione por etapas** (*stages*)
durante una misma simulación, trasplantando los pesos compatibles de una etapa a la
siguiente.

```
config2_Hydra.json  ──►  plantilla (template) de cada stage ┐
config3_Hydra_NN.json ─►  storage (hiperparámetros) +        ├─► Hydra ──► modelo flax
                          symm_wrapper (Z2 / Traslation)     ┘           (NNWrapper)
```

## 4.1 Conceptos

| Concepto | Qué es | Dónde se define |
|---|---|---|
| **Plantilla** (*template*) | Árbol de nombres de módulos que fija la topología de la red | `config2[selection]["stage<k>"]["template"]` |
| **Storage** | Hiperparámetros de cada clase de módulo (campos del dataclass flax) | `config3["storage"]` |
| **Módulo de flujo** (*flux*) | Combina submódulos: secuencia, proyección de momento, ramas paralelas… | `Hydra/NN/NN/FluxModules/` |
| **Módulo simple** (*single*) | Bloque de red: backbone (ViT2D, CvT3, CNN…) o cabeza (OutputHead…) | `Hydra/NN/NN/SingleModules/` |
| **Envoltorio de simetría** | Proyecta sobre un sector de Z2 o de traslaciones | `config3["symm_wrapper"]`, `Hydra/NN/NN/Symm/` |
| **Stage / eon** | Una arquitectura (y un sector) entrenada durante un bloque del schedule | `stage0`, `stage1`, … |
| **Código** (*code*) | Cadena de dígitos que identifica un nodo del árbol de parámetros (`"0"`, `"01"`, `"A"`) | Generado por Hydra; se usa en `load` y en el schedule |

### Esquema de config2

```json
{
  "selection": "CvT3OH000",
  "load_model": {"parameters": false, "sampler": false, "checkpoint": 0, "load_from": []},
  "CvT3OH000": {
    "stage0": {"template": {...}, "save_params": true},
    "stage1": {"template": {...}, "load": [["stage0", "A", "A"]],
               "change_attr": {...}, "symm_wrapper": {"Z2": {"trivial_Z2": false}}}
  }
}
```

Sólo cuenta la entrada indicada por `selection`; el resto del fichero es almacén personal
de experimentos. Convención de nombres: `<Módulo><Cabeza><n_y n_x z2>` más un sufijo
para variantes, p. ej. `CvT3OH221` = CvT3 + OutputHead en el sector k = (2,2), Z2 impar
(ver `Hydra.label_utils.experiment_name`).

### Esquema de config3

```json
{
  "print_arch": false,
  "symm_wrapper": {
    "ContrastCap": {"on": false, "scale_per_site": 0.45, "bound": "symmetric"},
    "Traslation": {"on": false, "irrep": [0, 1], "use_anchor": false, "save_memory": false},
    "Z2": {"on": true, "trivial_Z2": true, "symm_modulus": false}
  },
  "storage": {
    "CvT3": {"n_CP_blocks": [1, 3], "channels": [30, 60], "attn_heads": [2, 4],
             "kernel": [[3, 3], [3, 3]], "strides": [[2, 2], [1, 1]], "final_architecture": null},
    "OutputHead": {"d_model": 60, "only_phase": false}
  }
}
```

config2 y config3 se fusionan como `{**config2, **config3}` (`VMC_simulation.py`); si una
clave coincide, gana config3.

## 4.2 Plantillas

Una plantilla tiene **una sola clave raíz**. Reglas (`Hydra/NN/utils.py`):

* **Clave de flujo** (`Sequential`, `Sequivariant`, `SequivariantX`, `Transversal`,
  `SplitTraining`, `SingleModule`): su valor es un dict. Las entradas cuyo valor es un dict
  son submódulos (en orden de inserción); las que no lo son, hiperparámetros del flujo
  (`"irrep"`, `"coset"`, `"phase_mode"`, `"operation"`…). Los hijos se renombran por
  posición: `Seq_0, Seq_1…` (Sequential), `SeqV_i` (Sequivariant), `Trans_i`
  (Transversal), `Modulus`/`Phase` (SplitTraining), `Single` (SingleModule).
* **Clave de módulo simple** con valor `{}`: los hiperparámetros se copian de
  `storage[<nombre>]`.
  * Sufijos: `"MLP_2"` u `"OutputHead_b"` permiten repetir un módulo bajo el mismo objeto
    JSON; la clase **y** la entrada de storage se toman del nombre base (`storage["MLP"]`).
    Una entrada de storage con sufijo nunca se lee.
  * **No se admiten hiperparámetros en línea** dentro de la plantilla
    (`{"CvT3": {"channels": [4]}}` crea un módulo falso llamado `channels`). Para que dos
    copias de un módulo difieran, use `change_attr` (§4.5).
* **Referencia a otra etapa**: `{"stage0": {}}` reutiliza la red desnuda de esa etapa (sin
  envoltorios de simetría, que se vuelven a añadir).

Ejemplo (la red estándar de las campañas actuales):

```json
"template": {"Sequivariant": {"CvT3": {}, "OutputHead": {}, "irrep": [0, 0],
                              "phase_mode": "angle", "coset": [2, 2]}}
```

### Restricciones de nombres

Los hijos de un nodo se detectan porque su clave contiene (sensible a mayúsculas) alguna de
las subcadenas `Wrap, ARNN, NN, Single, Modulus, Phase, Seq, SeqV, SeqVX, Trans`. Por tanto
**ningún hiperparámetro puede contener esas subcadenas** (`phase_mode` u `only_phase` valen
porque van en minúscula). Además, cualquier clave que contenga `activation` y cuyo valor
sea una lista se convierte en una tupla de funciones (`utils.activation_dict`); por eso el
campo de activación de CvT3 se llama `ffn_act`.

## 4.3 De la plantilla al modelo

1. **Envoltorio principal**: `NNWrapper` (o `ARNNWrapper` si hay un módulo autorregresivo).
   `NNWrapper` recibe `(B, N)` y lo reordena a `(B, L0, L1, 1)`; devuelve `(B,)`.
   **Convención de ejes**: el eje 1 es la primera dimensión de la red (filas, «y») y el eje
   2 la segunda («x»); los irreps se escriben `(n_y, n_x)`.
2. **Envoltorios de simetría**: por cada entrada de `symm_wrapper` con `"on": true`, en el
   orden del dict (el primero es el más externo). Con el orden de config3: `Traslation(Z2(red))`.
3. **Red interior**: cada nodo `{"module", "setup"}` se instancia con su clase del
   registro. Se inyectan automáticamente `lattice_size` y/o `hilbert` a los módulos que los
   necesitan.

### Códigos de submódulo (code2path)

Cada nivel del árbol de parámetros añade un dígito (posición del hijo). Los niveles `NN`,
`ARNN`, `Z2Wrap` y `TWrap` no añaden dígito, de modo que activar Z2 no cambia los códigos.

| Red | Código | Ruta |
|---|---|---|
| Sequential(ViT2D, Head) | `"0"` | `("NN","Seq_0")` |
| Sequential(ViT2D, Head) | `"1"` | `("NN","Seq_1")` |
| Igual con Z2 | `"0"` | `("NN","Z2Wrap","Seq_0")` |
| — | `"A"` | Toda la red |

Hydra imprime al construir cada etapa un diagrama de cajas con el código de cada módulo
(`arch_diagram.py`), el árbol de parámetros (`print_arch: true` muestra todos los nodos) y
el número de parámetros. Un código inválido produce un error que lista los válidos.

## 4.4 Módulos de flujo

| Módulo | Campos (defecto) | Operación |
|---|---|---|
| `Sequential` | — | `x = m(x)` en orden; una `ConfigurationHead` al final recibe además la configuración |
| `SingleModule` | `mode=None` | `None`: identidad; `"modulus"`: `x + 0i`; `"phase"`: `1 + i·x` |
| `SplitTraining` | — | `Modulus(x) + 1j·Phase(x)` (ambos `(B,1)`) |
| `Transversal` | `operation="sum"`, `post_norm=False` | Ramas paralelas combinadas: `sum`, `sum_angles`, `product`, `mean`, `modulus_marshall`, `None` |
| `Sequivariant` | `irrep` (oblig.), `phase_mode="angle"`, `coset=None`, `eps`, `z_eps` | Proyección de momento (abajo) |
| `SequivariantX` | `irrep`, `eps` | Como Sequivariant, pero la fase sale de la configuración de entrada (no variacional) |

### Sequivariant: proyección sobre un momento

1. Todos los submódulos salvo el último forman el *backbone*, que debe devolver una malla
   `(B, H, W, C)` equivariante bajo traslaciones.
2. Con los caracteres χ_k(r) = exp(2πi(n_y r_y/H + n_x r_x/W)) sobre la malla de salida se
   forma z = Σ_r χ_k(r)·x[..., 0] (sólo el canal 0).
3. El último submódulo (la cabeza) da la log-amplitud. Una `ConfigurationHead`
   (`BackflowPairingHead`) recibe además la configuración de entrada.
4. `phase_mode`:
   * `"angle"` (por defecto): log ψ = cabeza + i·arg(z). La amplitud no se anula donde
     z → 0.
   * `"log"`: log ψ = cabeza + log z, es decir ψ = e^cabeza·z; ψ se anula de forma continua
     en z = 0. Mismos parámetros que `angle` (checkpoints intercambiables).
   * `"site"`: la cabeza da una log-amplitud compleja por sitio de la malla, F `(B, H, W)`
     (`SiteHead`, `PairComplexHead`), y ψ_k = Σ_r χ_k(r)·e^{F_r}: la proyección exacta de un
     estado sin restricciones, sin el canal 0. Con `"angle"` o `"log"` una cabeza por sitio
     da un ValueError al construir la red.

**`coset = (s_y, s_x)`**: la entrada se desplaza por todos los t ∈ {0..s_y−1}×{0..s_x−1} y
se combina ψ_k(x) = Σ_t e^{−ik·t} ψ(T_t x). Coste: s_y·s_x pasadas.

| | Sin coset | Con coset = stride total |
|---|---|---|
| Significado de `irrep` | Momento en la malla de salida (k = 2πn/H) | Momento de la red completa (k = 2πn/L) |
| Simetría exacta | Sólo traslaciones por el stride (T_s); se mezclan k y k + 2πa/s | Autoestado exacto de momento de toda la red |

Condiciones de exactitud: backbone equivariante con padding circular que devuelva la malla
(verificado por tests para CvT3, CvT, ViT2D, `CNN` con `final_architecture: null` y el
bloque de CNNLiang con `window_pooling=1`; `CNNLiang` no devuelve una malla, ver §4.6);
cabeza invariante (OutputHead, DeepOutputHead, ComplexHead, BoundedOutputHead y
CappedOutputHead suman sobre tokens; MPSHead suma sobre los desplazamientos del camino);
lados divisibles por el stride; `coset` igual al stride total (producto de `strides` en
CvT2/CvT3, `token_size` en ViT2D, producto de `strides` y `pooling_strides` en CNN).

> **Subespacio del stride.** Con stride (2,2) en una red L×L, los momentos (0,0),
> (π,π), (π,0) y (0,π) comparten los mismos caracteres sobre la malla de tokens: la misma
> red sirve para los cuatro cambiando sólo la fase del coset. (π/2,0) queda fuera.

### Envoltorio Z2

Sin parámetros. Opciones: `trivial_Z2` (`true`: ψ(x)+ψ(−x), sector par; `false`:
ψ(x)−ψ(−x), sector impar) y `symm_modulus` (sólo simetriza el módulo; no da un
autoestado exacto). Supone espines ±1. El ED de sector Z2 exige `sz_total = 0`.

### Envoltorio ContrastCap

Acota el **contraste** de la amplitud ya simetrizada con el estado de Néel,
c(x) = log|ψ(x)| − log|ψ(Néel)|:

* `bound: "symmetric"` (por defecto): log|ψ| → s·tanh(c/s), dentro de (−s, s);
* `bound: "upper"`: log|ψ| → cap(c) (= c si c ≤ 0, s·tanh(c/s) si no), sólo por arriba;

con s = `scale_per_site`·N (0.45 por defecto) y la fase sin tocar. El ancla
log ψ(Néel) se calcula en la misma pasada, con su gradiente (una configuración más
por llamada, en una llamada aparte).

* **Por qué.** Los autovalores pequeños del SR pueden seguir afilando una |ψ| ya picuda
  sin bajar la energía, hasta que el sampler se queda en pocas configuraciones. Una cota
  sobre log|ψ| (BOH, COH) actúa sobre un nivel arbitrario que deriva durante el
  entrenamiento; el contraste con una configuración fija, no. Néel es la configuración
  más probable del estado fundamental J1-J2 con J2 ≲ 0.6, así que la tanh es lineal
  donde están las muestras y sólo comprime las colas.
* **Por qué 0.45 y no 0.4.** En 6x6, J2 = 0.5, los estados convergidos (OH y SpinMPS)
  llegan a c = −15.5 en las configuraciones conectadas a las muestras, que s = 0.4·36 =
  14.4 no puede representar; los dos runs que colapsaron (SpinMPS, semilla 1234)
  llegaron a −20.4 y a +29. Con 0.45 (s = 16.2) cabe lo sano y no lo colapsado.
* **Sectores.** `"symmetric"` eleva toda amplitud a |ψ| ≥ e^−s·|ψ(Néel)|: sólo vale si
  ninguna configuración está prohibida por simetría, es decir k = (0,0) con Z2 par (y
  C4v A1 encima). `"upper"` deja los ceros en cero y es exacto en cualquier sector con
  ψ(Néel) ≠ 0, p. ej. k = (π,π) con Z2 impar. Donde ψ(Néel) = 0 por simetría (el resto
  de sectores) no vale ninguno.
* **Posición.** Debe ser el envoltorio más externo: la primera entrada de
  `symm_wrapper` con `"on": true` (si no, Hydra da un error). Necesita los dos lados
  pares.
* **Validación.** Al construir la red, el envoltorio lee la irrep de Sequivariant y las
  opciones de Z2 y C4v y da un ValueError si ψ(Néel) = 0 por simetría
  (e^{i(k_y+k_x)} ≠ 1; con Z2, e^{ik_y} o e^{ik_x} ≠ paridad; C4v distinto de A1) o si
  `"symmetric"` se usa fuera de k = (0,0) con Z2 par. La misma regla se comprueba antes,
  desde la configuración, en `validate_configs.py` y al empezar `VMC_simulation.py`
  (§4.5, regla c).
* **Coste.** Una configuración más por llamada. El ancla lleva una regla JVP propia
  (`jax.custom_jvp`: valor y gradiente g una vez, tangente ⟨g, dθ⟩), así que el
  jacobiano por muestra del SR no la repite por muestra: valor ×0.99 y jacobiano
  ×0.96 en CPU (SpinMPS 6x6, float32). Una regla VJP rompería el `jax.jvp` de la
  región de confianza del driver.

### Envoltorio C4v

Opción `irrep` (`"A1"`, `"A2"`, `"B1"`, `"B2"`; por defecto `"A1"`). Suma las 8 imágenes de
la configuración, ψ(x) = Σ_g χ(g)·ψ_w(g x), con g = r^k s^m (r: giro de 90° del array, s:
transposición) **alrededor del centro del array**: una plaqueta si L es par, un sitio si es
impar. Exige red cuadrada y cuesta 8 pasadas. Con una red autorregresiva Hydra construye
`ARC4v`, que admite además `subgroup` (`"C4"`, `"C2"`, `"Cs"`, `"D2d"`).

El resultado es un autoestado exacto de momento q sólo si **todas** sus operaciones dejan q
invariante módulo la red recíproca, es decir, si están en el grupo pequeño G_q
(`Hydra/little_groups.py`); si no, mezcla los momentos de la estrella de q.

| Momento (L par) | G_q | Irreps | ¿C4v? |
|---|---|---|---|
| Γ = (0, 0), M = (L/2, L/2) | C4v | A1, A2, B1, B2, E | sí |
| X = (L/2, 0) | C2v {E, C2, σ_y, σ_x} | A1, A2, B1, B2 | no |
| líneas Γ–X, Γ–M y X–M | un espejo | A′, A″ | no |
| posición general | C1 | A | no |

**Nombres y origen.** Una irrep se nombra por sus caracteres sobre las operaciones del
envoltorio (los de `C4V_IRREPS`: B1 par bajo los espejos axiales σ_x, σ_y e impar bajo los
diagonales). Con el origen en un sitio, como NetKet y las tablas cristalográficas, cada
operación difiere en una traslación t y su carácter en exp(+2πi q·t/L). En Γ, en las líneas
Γ–X y Γ–M y en la posición general los nombres coinciden; en una red par cambian en M
(A1 ↔ B2, A2 ↔ B1, E igual), en X y en la línea X–M. Por ejemplo, el estado `C4v` B2 en M es
el A1 con origen en un sitio. `irrep_catalog.py` da los dos nombres (§7.2).

### Envoltorio Traslation

Opciones `irrep`, `use_anchor`, `save_memory`. **Actualmente no es funcional** (llama a
`Translations2D` con argumentos que ya no existen). Para sectores de momento use
`Sequivariant` con `coset`.

## 4.5 Etapas, carga y trasplante de pesos

### Evolución (`Hydra.arch_evol`)

Al final de cada eon del schedule (§5.1) `VMC_simulation.train` llama a
`hydra.arch_evol`, crea un nuevo `MCState` y trasplanta los pesos:

1. Si la etapa actual tiene `save_params: true`, sus parámetros se guardan en memoria para
   etapas futuras; la inmediatamente anterior siempre está disponible.
2. `load` de la nueva etapa:
   * ausente → `[[etapa_previa, "A", "A"]]` (trasplantar todo lo compatible);
   * `[]` → inicialización aleatoria.
3. `symm_wrapper` de la etapa: modifica opciones de envoltorios existentes, p. ej.
   `{"Z2": {"trivial_Z2": false}}`. Los cambios son **acumulativos** para las etapas
   siguientes.
4. `change_attr`: `{"Módulo": {"atributo": valor, "_count": k}}`; sin `_count` cambia
   todas las apariciones, con `_count: k` se saltan las k primeras. **No se aplica en
   `stage0`**.
5. Se guarda `storage["stage<k>"]` (no use nombres de módulo que empiecen por `stage`).

### Instrucciones `load`

`[[origen, código_viejo, código_nuevo], ...]`:

* `origen`: `"stageK"` (guardada con `save_params` o la inmediatamente anterior) o
  `"stageX<i>"` = parámetros leídos de `load_model.load_from[i]` (sólo en `stage0`).
* Códigos o `"A"`. Ejemplo: `[["stage0","00","0"], ["stage0","01","1"]]`.

**Trasplante** (`greedy_transplant`): compatibles = misma forma y mismo tipo
(real/complejo); la precisión puede diferir (se convierte al dtype del destino). Primero se
emparejan hojas con la misma ruta relativa; las sobrantes se asignan al primer hueco
compatible libre (esto puede emparejar arrays no relacionados: use códigos precisos si las
arquitecturas difieren). Lo que no se rellena queda con inicialización aleatoria y se lista
como «random init».

### Arranque desde otra simulación (`load_model`)

| Campo | Significado |
|---|---|
| `parameters` | Cargar parámetros (requiere `stage0.load`) |
| `sampler` | Cargar el estado del sampler (cadenas) |
| `checkpoint` | Paso de checkpoint (sólo con rutas `*_checkpoint.orbax`) |
| `load_from` | Lista de orígenes |

Cada origen puede ser:

| Origen | Qué se carga |
|---|---|
| JSON de resultados | `_artifacts.parameters` / `sampler_state` (el mejor estado de la simulación) |
| Carpeta | El `*results*.json` más reciente bajo ella; si no hay (la simulación murió o sigue en marcha), el `*_best.orbax` más reciente |
| Glob | La coincidencia más reciente |
| `…_best.orbax[/modo[/stage<k>]]` | El mejor estado guardado por el keeper; si faltan niveles: modo preferido `best > best_energy > best_vscore > always`, última etapa |
| `…_checkpoint.orbax` | El paso `checkpoint` |

Los checkpoints guardados con varias GPUs se cargan en cualquier número de dispositivos
(restauración como arrays numpy).

### Compatibilidad de sectores

`VMC_simulation.py` (al empezar, antes de construir el sampler) y `validate_configs.py`
comprueban los sectores de todos los stages (`Hydra/sector_compatibility.py`) y dan todos
los errores a la vez (`IncompatibleSectorsError`):

* **(a) Grupo puntual y momento.** Con `C4v` activo, todas sus operaciones deben estar en el
  grupo pequeño del momento del stage (§4.4): se acepta en Γ y M y se rechaza en X. Con un
  backbone con stride y sin coset el momento sólo está fijado módulo L/s, y se comprueba así.
* **(b) Arranques en caliente.** Un stage con irrep puntual que carga pesos (`load` de otro
  stage, o `stageX<i>` de `load_model`) debe cargarlos de un stage cuyo sector contenga el
  suyo: el mismo (q, z2), o menos condiciones (sin momento, o el mismo momento sólo módulo un
  stride mayor; sin paridad), y con la misma irrep puntual si el origen la tenía. Los
  envoltorios proyectan entonces el estado ya entrenado sobre el sector del stage; así se
  puede proyectar primero sobre el grupo puntual y añadir el coset y el spin flip después (se
  anota). El sector de un run de `load_from` se lee de su `config_files/`:
  el stage del camino `_best.orbax/<modo>/stage<k>`, el del mejor estado del JSON de
  resultados o el último; de un checkpoint, sólo si todos los stages de ese run tienen el
  mismo sector (si no se puede leer, aviso). Sin grupo puntual, cambiar (q, z2) en un
  arranque en caliente es lo que hacen los hermanos de una clase de stride: se anota, no es
  error. Quitar el grupo puntual que tenía el origen da un aviso.

* **(c) ContrastCap.** La regla del propio envoltorio (`sector_problem`, §4.4) sobre el
  sector de su stage: ψ(Néel) ≠ 0 por simetría y `"symmetric"` sólo en el sector trivial.

* **(d) Real.** ψ + ψ* contiene q y −q: con un momento proyectado exige q ≡ −q (módulo L/s
  con stride), es decir 2q ≡ 0: (0, 0), (L/2, 0), (L/2, L/2).
* **(e) Simetrías de H.** Cada simetría sobre la que proyecta un stage (traslaciones por su
  stride, giro de espines, operaciones del envoltorio C4v) debe conmutar con H según declara
  el modelo en todos los puntos del barrido (§7.1): ni momento con `bc: open`, ni C4v con
  acoplos anisótropos u orden `snake_*`, ni Z2 con campo longitudinal. Si el modelo no
  declara nada, se suponen todas con un aviso.
* **(f) Cabezas de emparejamiento.** `BackflowPairingHead` empareja cada espín ↑ con uno ↓:
  ψ = 0 fuera de Sz = 0, así que exige `sz_total: 0` en config0 (si no, el sampler se queda
  en configuraciones de amplitud nula).

Un fallo al leer el origen de `load_from` (JSON roto, ficheros que faltan…) sólo da un aviso.
Un Z2 con `symm_modulus` no fija una paridad: para estas reglas el stage no tiene z2.
Los momentos se comparan como fracción de la red (q/L), así que un origen de otro tamaño se
compara por su momento físico.

## 4.6 Catálogo de módulos simples

Convenciones: la entrada llega como `(B, L0, L1, 1)`; un backbone devuelve una malla
`(B, H′, W′, C)` (o tokens aplanados `(B, N′, C)` donde se indica); una cabeza devuelve
log ψ `(B, 1)`. `final_architecture`, cuando no es `null`, añade pooling + cadena Dense
(normalmente se deja `null` y se usa una cabeza aparte).

### ViT2D — transformer de visión con atención posicional factorizada

| Campo | Significado |
|---|---|
| `token_size` | Tamaño del parche (ty, tx); debe dividir la red |
| `embedding_d` | Dimensión del embedding (divisible por `n_heads`) |
| `n_heads` | Cabezas; atención circulante aprendible independiente de la entrada |
| `n_blocks` | Bloques `x += Attn(LN(x)); x = MLP(x) + x` |
| `n_ffn_layers` | Capas Dense→LN→swish de la FFN |
| `final_architecture` | `null` |

Salida `(B, Ht, Wt, embedding_d)`; equivariante bajo traslaciones por el token. Soporta
`network_dtype`.

### CvT3 — transformer convolucional (backbone principal)

Por etapa: embedding convolucional `Conv(channels[i], kernel[i], strides[i], CIRCULAR)` →
`n_CP_blocks[i]` bloques → LayerNorm. Q, K, V: convolución *depthwise* 3×3 circular → LN →
1×1. Atención softmax multi-cabeza.

| Campo | Defecto | Significado |
|---|---|---|
| `n_CP_blocks` | — | Bloques por etapa (su longitud = nº de etapas) |
| `channels` | — | Canales por etapa (divisibles por `attn_heads`) |
| `attn_heads` | — | Cabezas por etapa |
| `kernel` | — | Kernel por etapa; **sólo afecta al embedding** (Q/K/V usan 3×3) |
| `strides` | — | Stride por etapa; el producto es el `coset` adecuado |
| `ffn_act` | `"swish"` | `swish, gelu, relu, elu, tanh` |
| `ffn_factor` | `2` | Anchura oculta de la FFN = factor·C |
| `ffn_out` | `"act_ln"` | `"act_ln"` (original: la rama residual es swish(LN(·)) ≥ −0.28) o `"linear"` (FFN estándar) |
| `norm` | `"mixed"` | `"mixed"` (original), `"pre"` o `"post"` |
| `attn_out_proj` | `false` | Proyección W_O tras las cabezas |
| `attn_bias` | `"none"` | `"none"` (original, como el CvT de Wu: atención sólo por contenido) o `"relative"` (sesgo posicional relativo, abajo) |
| `final_architecture` | `null` | — |

Los valores por defecto reproducen bit a bit la red original (checkpoints compatibles).
Las combinaciones de opciones están cubiertas por tests de equivariancia. Soporta
`network_dtype`. Experiencia práctica: en 6x6/8x8 el kernel 3x3 en el embedding entrena
mucho mejor que 5x5 (D4: −126.06 frente a −40.8 en 200 épocas en 8x8).

**Sesgo posicional relativo** (`attn_bias: "relative"`): las puntuaciones de cada bloque
pasan a ser QKᵀ/√d + P_h(r_i − r_j), con una tabla entrenable `rel_pos_bias` por cabeza y
desplazamiento periódico en la malla de tokens: la RPE del CTWF (arXiv:2503.10462, ec. 1,
que divide también P por √d; son las mismas funciones). Añade cabezas·H_t·W_t parámetros
por bloque (H_t × W_t = malla de tokens): 350 (0.3 %) en la CvT3 de 10x10 de `gen.py`
(malla 5x5: 50 en el bloque de 2 cabezas y 100 en cada uno de los tres de 4). Depende sólo
de r_i − r_j, así que conserva la equivariancia, y nace a cero: con la misma semilla la red
de partida es la de `"none"`, y un checkpoint de `"none"` se carga entero (`load` `"A"`);
las tablas aparecen como «random init» y empiezan a cero, de modo que ψ no cambia.

### CTWF — *convolutional transformer wave function* (arXiv:2503.10462)

La red de Chen, Naik y Heyl (Fig. 1 y ec. (1) del artículo) con su propia salida. Plantilla,
con `C4v` (A1) y `Z2` (par) activos en `symm_wrapper` para las 16 operaciones del artículo:

```json
"template": {"Sequivariant": {"CTWF": {}, "PairComplexHead": {}, "irrep": [0, 0],
                              "phase_mode": "site"}}
```

Red, sobre espines s = ±1:

1. Embedding: convolución 3×3 circular, 1 → c canales.
2. n bloques de tres subbloques residuales, x ← x + f(x/√(k+1)), con k = 0…3n−1 el índice
   global del subbloque. Esa división es la «Norm» del artículo: divide por la desviación
   típica esperada al inicializar, contando una unidad de varianza por el embedding y otra
   por cada subbloque sumado; no hay LayerNorm.
   * Conv Unit: f(x) = Conv_K×K(gelu(x)).
   * MHSA: f(x) = W_O·concat_h softmax((Q_h K_hᵀ + P_h)/√d)·V_h, con Q, K, V (c → d por
     cabeza) y W_O lineales sin sesgo y la codificación de posición relativa
     P_h[i, j] = p_h[(r_i − r_j) mod (L0, L1)]: una tabla L0×L1 por cabeza y bloque.
   * IRFFN: f(x) = Conv1×1(gelu(DWConv_K×K(gelu(Conv1×1(x))))), con 4c canales ocultos y la
     convolución central *depthwise*.
3. Salida x/√(3n+1): malla `(B, L0, L1, c)`.
4. `PairComplexHead` (sin parámetros): z_j = x_j + i·x_{j+c/2} para j < c/2 y
   F_r = log Σ_j e^{z_j(r)}; Sequivariant `"site"` da ψ_k(s) = Σ_r χ_k(r)·e^{F_r}. En
   k = 0 es el «Sum» del artículo, que promedia sobre canales y sitios (un factor constante).

Sin stride (un token por sitio) toda la red es equivariante bajo cualquier traslación, así
que la proyección a cualquier momento sale de la misma pasada (sin `coset`), y `C4v` con
`momentum` da el grupo pequeño fuera de Γ y M.

| Campo | Defecto | Significado |
|---|---|---|
| `n_blocks` | — | n, bloques [Conv Unit, MHSA, IRFFN] |
| `channels` | — | c, canales; par (la cabeza los empareja) |
| `n_heads` | — | h, cabezas de atención |
| `head_dim` | — | d, dimensión de Q, K y V por cabeza (el artículo usa d = c/h) |
| `kernel` | `[3, 3]` | Kernel de la Conv Unit y de la convolución depthwise de la IRFFN |
| `relative_positions` | `true` | P_h en la ec. (1); `false`: atención softmax sin posiciones (ablación de la Tabla I) |

Lo que el artículo no fija sigue la implementación pública de los autores
(`quantax.model.ConvTransformer`, github.com/ChenAo-Phys/quantax, commit 766d1cb de
diciembre de 2024, la versión vigente al publicarse el artículo): embedding 3×3 con stride 1;
sesgos en el embedding, la Conv Unit y las tres convoluciones de la IRFFN y ninguno en Q, K,
V y W_O; GELU con la aproximación tanh; un residuo por subbloque y ninguno dentro de la
IRFFN; la primera mitad de los canales es la parte real; inicialización LeCun normal
(embedding, Q, K, V, W_O y la depthwise) y He normal (Conv Unit y las dos 1×1 de la IRFFN),
con sesgos y p_h a cero. Con esas elecciones el número de parámetros es el del artículo
(`test_CTWF.py`):

| Red | n | c | d | h | Parámetros |
|---|---|---|---|---|---|
| 10x10 (Fig. 2) | 5 | 48 | 12 | 4 | 255 440 |
| 6x6, Tabla I (Q/K/V lineal, IRFFN conv, RPE) | 1 | 18 | 9 | 2 | 7 884 |
| 6x6, Tabla I, sin RPE | 1 | 18 | 9 | 2 | 7 812 |

El artículo no da n en 6x6: los parámetros fijan n = 1 (con n = 2 serían 15 588). La fila
sin RPE imprime c = 16, d = 8, pero su número de multiplicaciones-acumulaciones (MACs) es el
de la fila con RPE y c = 18, y con c = 16 saldrían 6 272 parámetros: es c = 18. Las demás
filas de la Tabla I son variantes que no se implementan; sus parámetros también salen con
n = 1: IRFFN sin la depthwise (7 164), Q/K/V con una convolución depthwise 3×3 por cabeza
delante de la proyección (+9·c·h: 8 136 y 7 208) y la atención factorizada (7 992).

**Coste en 10x10** (medido en CPU en float64, frente a la CvT3 de `gen.py`: 116 460
parámetros, stride 2 con coset): 255 440 parámetros, así que el Jacobiano del SR ocupa
2,2 veces más; 64 frente a 26 MFLOP por muestra en la pasada directa (1,02 frente a 0,41
GFLOP con C4v × Z2), y 295 frente a 158 MiB por muestra de memoria temporal en el Jacobiano
por muestra con C4v × Z2. La atención crece como N²: QKᵀ y AV son el 16 % de las operaciones
en 10x10, el 33 % en 16x16 y el 66 % en 32x32 (red de 10x10 del artículo), con h·N² pesos
de atención por bloque y muestra (4,2 M en 32x32 con h = 4).

Sigue `network_dtype`.

### Otros backbones

| Módulo | Resumen | Notas |
|---|---|---|
| `CvT` | CvT con kernel común (embedding y Q/K/V), stride 1, etapas terminadas en log_cosh | No sigue `network_dtype` |
| `CvT2` | Como CvT con kernel y stride por etapa | — |
| `CvTaps` | CvT con *adaptive polyphase sampling* en convs con stride | Salida aplanada `(B,N′,C)`: no sirve con Sequivariant |
| `CvTexp` | Varios kernels por bloque de atención (experimental) | Salida aplanada |
| `VViT` | ViT con cabeza propia | Probablemente roto bajo NNWrapper |
| `CNN` | Bloques Conv→LN→swish con padding circular (y avg-pooling opcional) | Con `final_architecture: null` devuelve la malla `(B,H′,W′,C)`, equivariante bajo el stride total (producto de `strides` y `pooling_strides`): sirve como backbone de Sequivariant con ese `coset` (tests de momento en 6x6 con OH, BOH y COH). OH, DOH, CH, BOH y COH dan bit a bit lo mismo que con la salida aplanada anterior; `SzaboOutput` aún espera `(B,N,C)` y no acepta la malla. Con una tupla (también `[]`) suma sobre la malla y aplica las Dense: `(B,C)` con `[]`. Con `use_pooling` la ventana del pooling es el `kernel` en cada bloque: en una malla de 3x3, un segundo bloque con pooling la promedia a una constante y la proyección con k ≠ 0 se anula |
| `CNNLiang` | Red de Liang et al. 2021 | Ansatz completo: suma la malla y devuelve `(B,1)` real, así que no sirve como backbone de Sequivariant. Equivariante completa sólo con `window_pooling=1`, pero entonces es afín en los espines (su única no linealidad es el max-pooling) |
| `MLP`, `CMLP` | Perceptrones real y complejo | `MLP.only_phase=true` siempre falla |
| `Jastrow_wrap`, `Factorized`, `FactorMod` | Ansätze simples | Pensados para entrada plana |
| `CNNPh`, `EDPPh`, `CNNClsf`, `CNNbinClsf`, `CNNSzabo` | Redes de fase | Uso experimental |
| `MarshallSign`, `CarreteSign` | Signo de Marshall / ancla de traslación | — |
| `ARViT` | Transformer autorregresivo (muestreo directo) | Activa `ARNNWrapper`; sin envoltorios de simetría |

### Cabezas

| Módulo | Campos | Salida |
|---|---|---|
| `OutputHead` | `d_model`, `only_phase=false` | Suma sobre tokens → LN → ramas real/imag Dense+LN → Σ log_cosh(z): `(B,1)` complejo. **Cabeza estándar con Sequivariant.** Sigue `network_dtype`. |
| `DeepOutputHead` | `d_model` (lista), `activations_real/imag` | Como OutputHead con cadenas Dense+LN (las activaciones no llegan a aplicarse) |
| `ComplexHead` | `d_model`, `only_phase` | Suma → LN → Dense complejo → Σ log_cosh |
| `BoundedOutputHead` (BOH) | `d_model`, `scale_per_site=0.4`, `modulus_init_scale=0.1` | Suma sobre tokens → LN → z; log ψ = s·tanh(a(z)/s) + i·φ(z), con a(z) = Σ_j log cosh(u_j·z + c_j), φ(z) = Σ_j log cosh(w_j·z + d_j), todos los parámetros reales y sin las LN de OutputHead; s = `scale_per_site`·N. Acota log\|ψ\| de la cabeza a [0, s). El kernel de a nace con `modulus_init_scale` veces la varianza de xavier (1.0 = xavier). Por qué: el SR tiene autovalores pequeños que, sobre una ψ muy picuda, la afilan aún más aunque la energía no mejore; la cota limita cuánto puede afilarla (precedente: salida tanh de escala fija en arXiv:2011.11214). `(B,1)` complejo. Sigue `network_dtype`. |
| `CappedOutputHead` (COH) | `d_model`, `scale_per_site=0.4` | Suma sobre tokens → LN → z; L(z) = log c + Σ_j log cosh(w_j·z + b_j), con w, b complejos (Dense complejo, como ComplexHead) y log c real entrenable (su parte imaginaria sólo sería una fase global); log ψ = cap(Re L) + i·Im L, cap(x) = x si x ≤ 0 y s·tanh(x/s) si x > 0 (pendiente 1 en 0). Acota log\|ψ\| < s sólo por arriba. Por qué: en J1-J2 1D, con esta cota convergen todos los runs, que sin ella divergían a menudo (sin comprobar aún en 2D). `(B,1)` complejo. Sigue `network_dtype`. |
| `MPSHead` | `bond_dim`, `n_mps=2`, `init_scale=1e-2` | MPS de backflow (arXiv:2603.14425): entrada la malla `(B,H,W,C)` del backbone (con stride/token (s_y,s_x), H = L0/s_y, W = L1/s_x: un sitio del MPS por token). A_r = 1 + T·LN(x_r) (D×D complejas, T común a todos los sitios); ψ = Σ_j Σ_c Tr ∏ A sobre el camino por filas desplazado c columnas: `(B,1)` complejo, invariante bajo las traslaciones de la malla (el coset añade las del token). Coste W·N·n_mps·D³ por muestra. Para arrancar de una red entrenada: `"Transversal": {"OutputHead": {}, "MPSHead": {}}` con `init_scale=1e-3` y `load` `[["stageX0","0","0"],["stageX0","1","10"]]`. Sigue `network_dtype`. |
| `PairComplexHead` | — | Sin parámetros: empareja los C canales (C par) en z_j = x_j + i·x_{j+C/2} y da F = log Σ_j e^{z_j} por sitio, `(B,H,W)` complejo; sólo con Sequivariant `"site"` (salida de CTWF, §4.6) |
| `BackflowPairingHead` (BPH) | `pairing_dim`, `hidden_dim=null` (4·`pairing_dim`), `pairing_signs="periodic"`, `decay_length_init=1.0`, `mean_field=null`, `mean_field_weight_init=0.5`, `dsl_eta_d=1.0`, `dsl_eta_xy=0.3` | Estado RVB proyectado con backflow (arXiv:2612.20042): ψ(s) = (−1)^{Σ_a r_a}·det Φ_{r_a r′_b}(s), filas en los sitios ↑ y columnas en los ↓, Φ_ij = ζ_ij Σ_c y↑_ic K_c(R_i − R_j) y↓_jc. Recibe la malla del backbone y la configuración: sólo como último módulo de `Sequential` o `Sequivariant`. `(B,1)` complejo, ψ real con signo. Exige `sz_total: 0`. Sigue `network_dtype`. Detalles abajo. |
| `SzaboOutput` | — | Para salidas aplanadas `(B,N,C)` |
| `Sum`, `Mean`, `FinalFF` | — | Reductores |

**Cabezas acotadas (BOH, COH).** N = L0·L1 sale de `lattice_size`, que Hydra inyecta.
Bajo Sequivariant la cota actúa en cada coset: con `phase_mode: "angle"`,
log|ψ_k| ≤ s + log(s_y·s_x); con `"log"` se suma además log|z| de la proyección, que no
está acotado. Con xavier (`modulus_init_scale` 1.0), a(z) ≈ 0.37·`d_model` al inicializar
(≈ 22 con `d_model` 60, sea cual sea la red) y la tanh de BOH nacería saturada en redes
pequeñas: a/s ≈ 3, 1.5, 0.85 y 0.55 en 4x4, 6x6, 8x8 y 10x10, con pendiente sech²(a/s) de
0.01, 0.2, 0.5 y 0.75 (ViT2D y CvT3, 256 configuraciones). Con el valor por defecto 0.1,
a ≈ 3 y a/s ≈ 0.5, 0.2 y 0.08 en 4x4, 6x6 y 10x10. COH nace con |Re L| < 1, donde cap es
casi la identidad: la cota sólo actúa si el nivel de Re L sube hasta s. Para arrancar desde una red con OutputHead, cargue sólo el
backbone (`load` `[["stageX0","0","0"]]`): los parámetros de las cabezas no se
corresponden.

**Cabeza de emparejamiento con backflow (BPH).** `BackflowPairingHead` convierte cualquier
backbone que devuelva una malla `(B,H,W,C)` en un estado RVB con backflow en el sector
Sz = 0 (arXiv:2612.20042):

1. Una LayerNorm de la malla y dos redes Dense → GELU → Dense dan un vector y↑_i y otro y↓_i
   de dimensión `pairing_dim` por sitio. Con tokens de t0×t1 sitios (H = L0/t0, W = L1/t1),
   la última Dense da los t0·t1 vectores de cada token, en el orden de la tokenización de
   ViT2D.
2. Φ_ij(s) = ζ_ij Σ_c y↑_ic(s)·K_c(R_i − R_j)·y↓_jc(s), con el núcleo
   K_c(R) = W_c(R mod L)·exp(−|R|/λ): un peso entrenable por desplazamiento y canal, una
   longitud λ entrenable que empieza en `decay_length_init` (en espaciados de red) y |R| la
   distancia de imagen mínima. Los ζ_ij = ±1 son fijos (`pairing_signs`): `"periodic"`
   (todos +1), `"antiperiodic"` (antiperiódico en las dos direcciones), `"antiperiodic_y"`
   (antiperiódico sólo a lo largo del eje 0, las filas) o `"pi_flux"` (flujo π por plaqueta
   en el gauge de Landau, ζ_ij = (−1)^{c_i(r_j − r_i)} con r fila y c columna; sólo lados
   pares).
3. ψ(s) = (−1)^{Σ_a r_a}·det Φ_{r_a r′_b}, con filas en los N/2 sitios ↑ y columnas en los N/2
   ↓, en orden creciente (índices por filas desde 0). El signo es el de ordenar los fermiones
   (↑ antes que ↓) y hace que ψ sea exactamente el pfaffiano fermiónico Pf[Φ^{s_i s_j}_ij]
   (test contra la expansión del pfaffiano). El determinante suma los (N/2)! recubrimientos
   por enlaces ↑↓, cada uno con el producto de sus Φ.

Los parámetros son reales: ψ es real con signo, log ψ = log|det| + iπ·[ψ < 0]. Fuera de
Sz = 0, ψ = 0 (log ψ = finfo.min); la regla (f) de §4.5 exige `sz_total: 0`.

*Momento.* Con un backbone equivariante bajo todas las traslaciones, el estado tiene momento
(0, 0) en una red de lados pares para cualquier `pairing_signs`, y
Σ_t e^{−ik·t} ψ(T_t s) = 0 para k ≠ 0 (tests): sumar traslaciones no da otro momento. Por eso:

| Plantilla | Sector |
|---|---|
| `{"Sequential": {"CvT3": {}, "BackflowPairingHead": {}}}` | k = (0, 0): el estado del artículo; backbone sin stride |
| `{"Sequivariant": {"CvT3": {}, "BackflowPairingHead": {}, "irrep": [n_y, n_x], "phase_mode": "log"}}` | Cualquier k: ψ_k = ψ·z, con z = Σ_r χ_k(r)·x_r0 del canal 0 del backbone; con tokens, `coset` igual al token |

C4v y Z2 proyectan encima como con cualquier otra cabeza; el estado no es simétrico bajo C4v,
así que las otras irreps de (0, 0) salen proyectando. Coste por configuración:
N²·`pairing_dim` productos para Φ y una LU de (N/2)×(N/2), pequeño frente al backbone (en
10x10, unas 10⁵ operaciones el determinante frente a unas 10⁸ un ViT de 16 bloques).

*Sesgo de campo medio* (`mean_field: "dsl"`): Φ → Φ + β·g^DSL, como en el artículo (Fig. 4),
con β entrenable (empieza en `mean_field_weight_init`) y g^DSL fija: la función de
emparejamiento del líquido de espín de Dirac Z2 (ansatz Z2Azz13 de Hu, Becca, Parola y
Sorella, PRB 88, 060402 (2013)), normalizada a max|g| = 1 (`SingleModules/mean_field.py`).
Su hamiltoniano de campo medio tiene hopping t = 1 a primeros vecinos, apareamiento
d_{x²−y²} `dsl_eta_d` (+ en x, − en y) y d_xy `dsl_eta_xy` en los enlaces (±2, ±2), que
deja los puntos de Dirac en (±π/2, ±π/2); g sale de los N orbitales de energía negativa de
la matriz de Bogoliubov tras la transformación partícula-hueco de los ↓ (g = A·B⁻¹), y un
test la compara con el estado fundamental exacto del hamiltoniano BCS en el espacio de
Fock (2x4). Las condiciones de contorno evitan los modos cero: antiperiódicas en los dos
ejes si L ≡ 0 (mod 4) y sólo en el eje 0 si L ≡ 2 (mod 4); `pairing_signs` debe tener las
mismas (`"antiperiodic"` o `"antiperiodic_y"`; si no, ValueError), para que la red y el
sesgo se transformen igual bajo traslaciones. Valores por defecto: η_xy = 0.3 minimiza la
energía exacta del DSL proyectado en 4x4 J1-J2 (J2 = 0.5): −33.515 frente a −33.832; en 4x4
la energía no depende de η_d (se deja 1, el valor del flujo π). En 6x6 (VMC, 9600 muestras,
unidades de Pauli, exacta −72.549): −71.32(2) con los valores por defecto, −71.40(2) con
η_d = 1.6, −71.0 con η_d = 2.5 y −69.9 con η_d = 4. Limitación: con L ≡ 2 (mod 4) las
condiciones periódicas en los dos ejes dejan (π, π) llena sin apareamiento (B singular,
sin g finita), así que se usa antiperiódica en un eje: el estado de campo medio no es
simétrico bajo C4 (la proyección C4v lo restaura).

## 4.7 Precisión numérica de la red

Ver §5.5. Resumen: `network_dtype: "float32"` ejecuta ViT2D, CvT3, CTWF y sus cabezas en float32
con parámetros, Jacobiano y SR en float64 (unas 4 veces más rápido); `matmul_precision`
debe quedarse en `"highest"`.

## 4.8 Añadir un módulo nuevo

1. Escribir un `nn.Module` de flax en `Hydra/NN/NN/SingleModules/MiRed.py`:
   * los campos del dataclass son los hiperparámetros (las listas JSON llegan como tuplas);
   * evite nombres de campo con las subcadenas reservadas (§4.2);
   * entrada `(B, L0, L1, 1)`; para usarlo bajo `Sequivariant`, devuelva una malla
     equivariante `(B,H,W,C)` con padding circular;
   * para soportar float32, use un global `DTYPE` del módulo para `dtype`/`param_dtype`,
     convierta la entrada con `x.astype(DTYPE)` y registre el módulo en
     `precision._MODULES`;
   * no use convoluciones agrupadas (falla `jax.jacrev` bajo la malla de NetKet): use
     `toolbox.DepthwiseConv`;
   * una cabeza que necesite también la configuración de espines hereda de
     `ConfigurationHead` (`SingleModules/ConfigurationHead.py`): `Sequential` y
     `Sequivariant` la llaman con `(features, configuration)`.
2. Exportarlo en `Hydra/NN/NN/SingleModules/__init__.py`.
3. En `Hydra/NN/__init__.py`: importarlo, añadirlo a `__all_single__` y a
   `REGISTRY_SINGLE`; si necesita la forma de la red o el espacio de Hilbert, añadirlo a
   `LATTICE_SIZE` o `HILBERT`.
4. Añadir `storage["MiRed"]` en config3 y usarlo en una plantilla como `{"MiRed": {}}`.
5. Verificar con `pytests/test_equivariance` (`_trasl_equiv_check.traslation_equivariant`),
   `pytests/test_hydra` y `pytests/test_diagram`.

Para un **módulo de flujo** nuevo: `REGISTRY_FLUX`, `__all_flux__`,
`flux_submodule_dict` (nombre exacto del campo hijo), rama en `get_submodules`, la etiqueta
en `submodule_tags` y, si la aridad es variable, `undefined_submodule_number`. Para un
**envoltorio de simetría**: `REGISTRY_SYMM`, `__all_symm__`, `symm_submodule_dict`
(`"<X>Wrap"`), su entrada en `config3.symm_wrapper` y, si fija un sector, ampliar
`exact_diagonalization._sector`.
